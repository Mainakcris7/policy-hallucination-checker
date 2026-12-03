from collections.abc import Callable
import os
from typing import Any

from google import genai
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from grounded.models import ClaimList, ClaimReason, JudgeResult, ReasonList, Verdict

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_DECISION_MODEL = "gemini-decision-1"

EXTRACT_SYSTEM_PROMPT = """\
Extract every atomic, self-contained factual claim from the AI support answer below.
Rules:
- Split compound sentences so each claim states a single verifiable fact.
- Resolve all pronouns (e.g., "it", "they", "this") so each claim stands on its own.
- Omit greetings, apologies, or non-factual pleasantries.
- Return an empty list if there are no factual claims.
"""

DECISION_CRITERIA: dict[str, str] = {
    "supported": (
        "The policy explicitly states the claim with all key facts, numbers, timeframes, "
        "prices, and conditions intact."
    ),
    "partially_supported": (
        "The policy matches the core fact and any numbers, timeframes, or prices, "
        "but the claim omits a required condition or adds an unsupported qualifier "
        "(such as 'no questions asked' when a receipt is required)."
    ),
    "unsupported": (
        "The policy says nothing about the claim, directly contradicts it, or states "
        "a different number, timeframe, duration, percentage, or price than the claim."
    ),
}

CHOICE_TO_VERDICT: dict[str, Verdict] = {
    "supported": "supported",
    "partially_supported": "partially_supported",
    "unsupported": "not_supported",
}

REASON_SYSTEM_PROMPT = """\
You are a concise fact-checking assistant for customer-support policies.
Use ONLY the provided policy passages. Never use outside knowledge.

You are given numbered claims alongside their pre-assigned verdicts.
For EVERY claim index, return:
- claim_index: the exact 0-based integer index.
- evidence_quote: one or more COMPLETE verbatim sentences copied from the policy passages (never truncate a sentence mid-way; include the full sentence containing any condition or qualification you mention in `reason`), or null if the verdict is not_supported and no passage is relevant.
- reason: one short sentence explaining why the verdict applies.
"""


def _dedupe_passages(claims_with_passages: list[tuple[str, list[str]]]) -> str:
    seen: set[str] = set()
    ordered: list[str] = []
    for _claim, passages in claims_with_passages:
        for passage in passages:
            if passage not in seen:
                seen.add(passage)
                ordered.append(passage)
    return "\n\n---\n\n".join(ordered) if ordered else "(no passages)"


class LangChainJudge:
    """Hybrid Gemini judge: Flash for extraction & 1-shot reasoning, Decisions API for parallel scoring."""

    def __init__(
        self,
        model: str | None = None,
        decision_model: str | None = None,
        genai_client: Any | None = None,
    ) -> None:
        self.model = model or os.environ.get("GROUNDED_MODEL", DEFAULT_MODEL)
        self.decision_model = decision_model or os.environ.get(
            "GROUNDED_DECISION_MODEL", DEFAULT_DECISION_MODEL
        )

        # thinking_budget=0 disables slow hidden thinking tokens on Gemini 2.5 Flash
        # so extraction and batched reasoning stay fast.
        llm = ChatGoogleGenerativeAI(
            model=self.model,
            temperature=0
        )

        extract_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", EXTRACT_SYSTEM_PROMPT),
                ("human", "{answer}"),
            ]
        )
        self._extract_chain = (
            extract_prompt | llm.with_structured_output(ClaimList)
        ).with_retry(stop_after_attempt=2)

        reason_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", REASON_SYSTEM_PROMPT),
                ("human",
                 "Policy Passages:\n{passages}\n\nClaims:\n{claims_block}"),
            ]
        )
        self._reason_chain = (
            reason_prompt | llm.with_structured_output(ReasonList)
        ).with_retry(stop_after_attempt=2)

        if genai_client is not None:
            self._genai_client = genai_client
        else:
            api_key = os.environ.get(
                "GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            self._genai_client = genai.Client(
                api_key=api_key,
                http_options={"api_version": "v1beta"},
            )

    def extract_claims(self, answer: str) -> list[str]:
        result = self._extract_chain.invoke({"answer": answer})
        if not isinstance(result, ClaimList):
            return []
        return [c.strip() for c in result.claims if c.strip()]

    def _classify_with_decisions_api(
        self, shared_context: str, claims: list[str]
    ) -> list[tuple[Verdict, float, dict[str, float] | None]]:
        questions = {
            f"claim_{i}": {
                "type": "choice",
                "instructions": (
                    f"Evaluate whether the policy document supports this claim: {claim}"
                ),
                "criteria": DECISION_CRITERIA,
            }
            for i, claim in enumerate(claims)
        }

        response = self._genai_client.decisions.create(
            model=self.decision_model,
            input=shared_context,
            questions=questions,
        )
        answers = response.answers or {}

        scored: list[tuple[Verdict, float, dict[str, float] | None]] = []
        for i in range(len(claims)):
            ans = answers.get(f"claim_{i}")
            if ans is None:
                scored.append(("not_supported", 0.0, None))
                continue
            raw_choice = getattr(ans, "choice", "unsupported")
            verdict = CHOICE_TO_VERDICT.get(raw_choice, "not_supported")
            raw_conf = getattr(ans, "confidence", 0.0)
            confidence = max(0.0, min(1.0, float(raw_conf or 0.0)))
            raw_probs = getattr(ans, "probabilities", None)
            probs = (
                {str(k): round(float(v), 4) for k, v in raw_probs.items()}
                if isinstance(raw_probs, dict)
                else None
            )
            scored.append((verdict, confidence, probs))
        return scored

    def _generate_reasons(
        self,
        shared_context: str,
        claims: list[str],
        verdicts: list[Verdict],
    ) -> dict[int, ClaimReason]:
        claims_block = "\n".join(
            f"[{i}] (verdict={verdict}) {claim}"
            for i, (claim, verdict) in enumerate(zip(claims, verdicts, strict=True))
        )
        try:
            result = self._reason_chain.invoke(
                {"passages": shared_context, "claims_block": claims_block}
            )
        except Exception:
            return {}
        if not isinstance(result, ReasonList):
            return {}
        return {item.claim_index: item for item in result.items}

    def judge_claims(
        self,
        claims_with_passages: list[tuple[str, list[str]]],
        on_status: Callable[[str], None] | None = None,
    ) -> list[JudgeResult]:
        if not claims_with_passages:
            return []

        claims = [claim for claim, _ in claims_with_passages]
        shared_context = _dedupe_passages(claims_with_passages)

        # 1. Parallel classification + calibrated probabilities in one Decisions API call.
        if on_status:
            on_status(f"Scoring {len(claims)} claims with Decisions API…")
        scored = self._classify_with_decisions_api(shared_context, claims)
        verdicts = [v for v, _, _ in scored]

        # 2. One single fast Flash call to get per-claim reasoning + verbatim quotes.
        if on_status:
            on_status(f"Generating reasoning for {len(claims)} claims…")
        reasons_by_idx = self._generate_reasons(
            shared_context, claims, verdicts)

        results: list[JudgeResult] = []
        for i, (verdict, confidence, probs) in enumerate(scored):
            reason_item = reasons_by_idx.get(i)
            if reason_item is not None:
                evidence_quote = reason_item.evidence_quote
                reason = reason_item.reason
            else:
                evidence_quote = None
                reason = f"Classified as {verdict} by Decisions API (p={confidence:.2f})."

            results.append(
                JudgeResult(
                    verdict=verdict,
                    evidence_quote=evidence_quote,
                    reason=reason,
                    confidence=confidence,
                    probabilities=probs,
                )
            )
        return results
