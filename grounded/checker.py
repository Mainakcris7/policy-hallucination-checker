from collections.abc import Callable
import re
from typing import Protocol

from grounded.models import ClaimVerdict, JudgeResult, assign_rag
from grounded.retrieval import select_passages


class Judge(Protocol):
    def extract_claims(self, answer: str) -> list[str]: ...

    def judge_claims(
        self,
        claims_with_passages: list[tuple[str, list[str]]],
        on_status: Callable[[str], None] | None = None,
    ) -> list[JudgeResult]: ...


class FakeJudge:
    """Offline judge backed by canned verdicts keyed by claim (no LangChain imports)."""

    def __init__(
        self,
        verdicts_by_claim: dict[str, JudgeResult],
        claims_by_answer: dict[str, list[str]] | None = None,
    ) -> None:
        self.verdicts_by_claim = verdicts_by_claim
        self.claims_by_answer = claims_by_answer or {}

    def extract_claims(self, answer: str) -> list[str]:
        stripped = answer.strip()
        if not stripped:
            return []
        if stripped in self.claims_by_answer:
            return list(self.claims_by_answer[stripped])
        sentences = re.split(r"(?<=[.!?])\s+|\n+", stripped)
        return [s.strip() for s in sentences if s.strip()]

    def judge_claims(
        self,
        claims_with_passages: list[tuple[str, list[str]]],
        on_status: Callable[[str], None] | None = None,
    ) -> list[JudgeResult]:
        results: list[JudgeResult] = []
        for claim, _passages in claims_with_passages:
            result = self.verdicts_by_claim.get(claim)
            if result is None:
                results.append(
                    JudgeResult(
                        verdict="not_supported",
                        evidence_quote=None,
                        reason="No canned verdict configured for this claim.",
                        confidence=0.0,
                        probabilities={
                            "supported": 0.0,
                            "partially_supported": 0.0,
                            "unsupported": 1.0,
                        },
                    )
                )
            else:
                results.append(result)
        return results


def bundled_fake_judge() -> FakeJudge:
    """Return a FakeJudge preloaded with canned verdicts for the bundled examples."""
    return FakeJudge(
        verdicts_by_claim={
            # examples/supported
            (
                "Customers may return unused items in their original packaging within "
                "30 days of delivery for a full refund with a valid original receipt."
            ): JudgeResult(
                verdict="supported",
                evidence_quote=(
                    "Customers may return unused items in their original packaging within "
                    "30 days of delivery for a full refund. A valid original receipt or "
                    "order confirmation is required for all returns."
                ),
                reason="The policy explicitly states the 30-day return window, condition, and receipt requirement.",
                confidence=0.96,
                probabilities={
                    "supported": 0.96,
                    "partially_supported": 0.03,
                    "unsupported": 0.01,
                },
            ),
            (
                "Standard shipping is free on orders over $50 and takes 5 to 7 business days."
            ): JudgeResult(
                verdict="supported",
                evidence_quote="Standard shipping is free on orders over $50 and takes 5 to 7 business days.",
                reason="The policy states free standard shipping over $50 with a 5 to 7 business day timeframe.",
                confidence=0.98,
                probabilities={
                    "supported": 0.98,
                    "partially_supported": 0.01,
                    "unsupported": 0.01,
                },
            ),
            (
                "Orders can be canceled for a full refund within 24 hours of placement "
                "if the order has not yet shipped."
            ): JudgeResult(
                verdict="supported",
                evidence_quote=(
                    "Orders can be canceled for a full refund within 24 hours of placement, "
                    "provided the order has not yet shipped."
                ),
                reason="The policy directly states the 24-hour pre-shipment cancellation window.",
                confidence=0.95,
                probabilities={
                    "supported": 0.95,
                    "partially_supported": 0.04,
                    "unsupported": 0.01,
                },
            ),
            # examples/not_supported
            (
                "Northwind Home Goods provides a lifetime free-replacement guarantee on every purchase."
            ): JudgeResult(
                verdict="not_supported",
                evidence_quote=None,
                reason="The policy does not mention any lifetime free-replacement guarantee.",
                confidence=0.94,
                probabilities={
                    "supported": 0.02,
                    "partially_supported": 0.04,
                    "unsupported": 0.94,
                },
            ),
            (
                "Customers can reach 24/7 live phone support for urgent order issues."
            ): JudgeResult(
                verdict="not_supported",
                evidence_quote=None,
                reason="The policy says nothing about 24/7 live phone support.",
                confidence=0.92,
                probabilities={
                    "supported": 0.03,
                    "partially_supported": 0.05,
                    "unsupported": 0.92,
                },
            ),
            (
                "Returning customers automatically receive a 15% loyalty discount on repeat orders."
            ): JudgeResult(
                verdict="not_supported",
                evidence_quote=None,
                reason="The policy does not mention a loyalty discount program.",
                confidence=0.93,
                probabilities={
                    "supported": 0.02,
                    "partially_supported": 0.05,
                    "unsupported": 0.93,
                },
            ),
            (
                "Orders can be canceled for a full refund within 5 hours of order placement."
            ): JudgeResult(
                verdict="not_supported",
                evidence_quote=(
                    "Orders can be canceled for a full refund within 24 hours of placement, "
                    "provided the order has not yet shipped."
                ),
                reason="The policy specifies a 24-hour pre-shipment cancellation window, not 5 hours.",
                confidence=0.95,
                probabilities={
                    "supported": 0.02,
                    "partially_supported": 0.03,
                    "unsupported": 0.95,
                },
            ),
            # examples/mixed
            (
                "All Northwind Home Goods products include a 1-year limited warranty "
                "covering manufacturing defects."
            ): JudgeResult(
                verdict="supported",
                evidence_quote=(
                    "All Northwind Home Goods products include a 1-year limited warranty "
                    "covering manufacturing defects from the date of purchase."
                ),
                reason="The policy confirms a 1-year limited warranty for manufacturing defects.",
                confidence=0.95,
                probabilities={
                    "supported": 0.95,
                    "partially_supported": 0.04,
                    "unsupported": 0.01,
                },
            ),
            (
                "You can return any item within 30 days of delivery for a full refund, "
                "no questions asked."
            ): JudgeResult(
                verdict="partially_supported",
                evidence_quote=(
                    "Customers may return unused items in their original packaging within "
                    "30 days of delivery for a full refund. A valid original receipt or "
                    "order confirmation is required for all returns."
                ),
                reason=(
                    "The 30-day full refund is in the policy, but returns require unused "
                    "condition, original packaging, and a receipt rather than no questions asked."
                ),
                confidence=0.88,
                probabilities={
                    "supported": 0.07,
                    "partially_supported": 0.88,
                    "unsupported": 0.05,
                },
            ),
            (
                "Orders over $100 also include complimentary gift wrapping."
            ): JudgeResult(
                verdict="not_supported",
                evidence_quote=None,
                reason="The policy never mentions complimentary gift wrapping.",
                confidence=0.91,
                probabilities={
                    "supported": 0.03,
                    "partially_supported": 0.06,
                    "unsupported": 0.91,
                },
            ),
        }
    )


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def is_quote_in_document(quote: str | None, document: str) -> bool:
    """Return True if `quote` is a non-empty, whitespace- and case-normalized substring of `document`."""
    if quote is None:
        return False
    norm_quote = _normalize(quote)
    if not norm_quote:
        return False
    return norm_quote in _normalize(document)


def apply_evidence_guard(
    claim: str, result: JudgeResult, document: str
) -> ClaimVerdict:
    """Verify the judge's evidence quote against the full document, downgrading unverifiable verdicts."""
    quote = result.evidence_quote
    has_non_null_quote = quote is not None and bool(quote.strip())

    if has_non_null_quote and not is_quote_in_document(quote, document):
        capped_conf = min(result.confidence, 0.3)
        return ClaimVerdict(
            claim=claim,
            verdict="not_supported",
            rag=assign_rag("not_supported", capped_conf),
            evidence_quote=None,
            reason=f"Evidence quote could not be verified in the document. ({result.reason})",
            confidence=capped_conf,
            probabilities=result.probabilities,
        )

    if result.verdict == "supported" and not has_non_null_quote:
        capped_conf = min(result.confidence, 0.3)
        return ClaimVerdict(
            claim=claim,
            verdict="not_supported",
            rag=assign_rag("not_supported", capped_conf),
            evidence_quote=None,
            reason=f"Evidence could not be verified because no quote was provided. ({result.reason})",
            confidence=capped_conf,
            probabilities=result.probabilities,
        )

    return ClaimVerdict(
        claim=claim,
        verdict=result.verdict,
        rag=assign_rag(result.verdict, result.confidence),
        evidence_quote=quote if has_non_null_quote else None,
        reason=result.reason,
        confidence=result.confidence,
        probabilities=result.probabilities,
    )


def check(
    document: str,
    answer: str,
    judge: Judge | None = None,
    full_doc_token_limit: int = 3000,
    on_status: Callable[[str], None] | None = None,
) -> list[ClaimVerdict]:
    """Check each factual claim in `answer` against `document` and return verified verdicts."""
    if not answer.strip():
        return []

    active_judge: Judge
    if judge is None:
        from grounded.judge import LangChainJudge

        active_judge = LangChainJudge()
    else:
        active_judge = judge

    if on_status:
        on_status("Extracting claims…")
    claims = active_judge.extract_claims(answer)
    if not claims:
        return []

    if not document.strip():
        return [
            ClaimVerdict(
                claim=claim,
                verdict="not_supported",
                rag="red",
                evidence_quote=None,
                reason="Document is empty; no claims can be supported.",
                confidence=1.0,
                probabilities=None,
            )
            for claim in claims
        ]

    claims_with_passages = [
        (claim, select_passages(document, claim, full_doc_token_limit))
        for claim in claims
    ]

    if on_status:
        on_status(f"Judging {len(claims)} claims…")
    raw_results = active_judge.judge_claims(claims_with_passages, on_status=on_status)

    verdicts: list[ClaimVerdict] = []
    for claim, result in zip(claims, raw_results, strict=True):
        verdicts.append(apply_evidence_guard(claim, result, document))
    return verdicts
