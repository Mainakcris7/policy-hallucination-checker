from io import StringIO
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from rich.console import Console

from grounded.checker import FakeJudge, bundled_fake_judge, check
from grounded.cli import main
from grounded.models import ClaimVerdict, JudgeResult, assign_rag
from grounded.render import VERDICT_STYLES, render
from grounded.retrieval import select_passages, tokenize

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _norm_ws(text: str) -> str:
    return " ".join(text.split())


def _extract_rendered_text(output: str, fmt: str) -> str:
    """Normalize rendered output so wrapped lines inside Rich panels/tables can be matched."""
    if fmt == "pretty":
        without_borders = re.sub(r"[│┌┐└┘─]+", " ", output)
        return _norm_ws(without_borders)
    if fmt == "table":
        # Rich wraps Claim and Evidence side-by-side in columns; reconstruct each column.
        verdict_parts: list[str] = []
        claim_parts: list[str] = []
        for line in output.splitlines():
            if line.startswith("│"):
                cells = [c.strip() for c in line.split("│")[1:-1]]
                if len(cells) >= 6:
                    verdict_parts.append(cells[2])
                    claim_parts.append(cells[4])
        return _norm_ws(" ".join(verdict_parts + claim_parts))
    return _norm_ws(output)


# --- Full pipeline on the three bundled examples ---


@pytest.mark.parametrize("case", ["supported", "not_supported", "mixed"])
def test_bundled_examples_full_pipeline(case: str) -> None:
    case_dir = EXAMPLES_DIR / case
    policy = (case_dir / "policy.md").read_text(encoding="utf-8")
    answer = (case_dir / "answer.txt").read_text(encoding="utf-8")
    expected = json.loads((case_dir / "expected.json").read_text(encoding="utf-8"))

    verdicts = check(policy, answer, judge=bundled_fake_judge())

    assert len(verdicts) == len(expected)
    for actual, exp in zip(verdicts, expected, strict=True):
        assert actual.claim == exp["claim"]
        assert actual.verdict == exp["verdict"]


# --- Self-check evidence guard ---


@pytest.mark.parametrize("raw_verdict", ["supported", "partially_supported"])
def test_guard_downgrades_fabricated_quote(raw_verdict: str) -> None:
    document = "Standard shipping takes 5 to 7 business days."
    claim = "Standard shipping takes 5 to 7 business days."
    fake = FakeJudge(
        verdicts_by_claim={
            claim: JudgeResult(
                verdict=raw_verdict,  # type: ignore[arg-type]
                evidence_quote="Overnight drone delivery is always free.",
                reason="Matched shipping rule.",
                confidence=0.95,
            )
        }
    )

    verdicts = check(document, claim, judge=fake)

    assert len(verdicts) == 1
    assert verdicts[0].verdict == "not_supported"
    assert verdicts[0].evidence_quote is None
    assert verdicts[0].confidence <= 0.3
    assert "could not be verified" in verdicts[0].reason.lower()


def test_guard_downgrades_supported_without_quote() -> None:
    document = "Standard shipping takes 5 to 7 business days."
    claim = "Standard shipping takes 5 to 7 business days."
    fake = FakeJudge(
        verdicts_by_claim={
            claim: JudgeResult(
                verdict="supported",
                evidence_quote=None,
                reason="Supported by policy.",
                confidence=0.9,
            )
        }
    )

    verdicts = check(document, claim, judge=fake)

    assert len(verdicts) == 1
    assert verdicts[0].verdict == "not_supported"
    assert verdicts[0].evidence_quote is None
    assert verdicts[0].confidence <= 0.3
    assert "could not be verified" in verdicts[0].reason.lower()


# --- Passage selection (short-doc and BM25 paths) ---


def test_select_passages_short_doc_returns_full_document() -> None:
    doc = "Orders can be returned within 30 days with a receipt."
    passages = select_passages(doc, "Can I return an order?", full_doc_token_limit=3000)
    assert passages == [doc]


def test_select_passages_long_doc_uses_bm25_and_finds_relevant_chunk() -> None:
    filler = [
        f"Section {i}: General warehouse packing guidelines and pallet labeling instructions apply to all shipments."
        for i in range(12)
    ]
    target = (
        "Special Warranty Clause: Ceramic cookware carries a 2-year replacement "
        "warranty against thermal cracking under normal stovetop use."
    )
    long_doc = "\n\n".join(filler[:6] + [target] + filler[6:])

    passages = select_passages(
        long_doc,
        "Does ceramic cookware have a thermal cracking warranty?",
        full_doc_token_limit=50,
    )

    assert 1 <= len(passages) <= 5
    assert any("thermal cracking" in p for p in passages)


def test_select_passages_tokenizer_handles_case_and_punctuation() -> None:
    assert tokenize("Refund.") == ["refund"]

    filler = [
        f"Paragraph {i}: Account security requires strong passwords and two-factor login verification."
        for i in range(10)
    ]
    refund_chunk = "Customers receive a full refund within 14 days of inspection."
    long_doc = "\n\n".join(filler[:5] + [refund_chunk] + filler[5:])

    passages = select_passages(long_doc, "Refund.", full_doc_token_limit=30)

    assert any("full refund" in p for p in passages)


# --- Edge cases ---


def test_empty_answer_returns_empty_list() -> None:
    policy = "All sales are final."
    assert check(policy, "   \n  ", judge=bundled_fake_judge()) == []


def test_empty_document_returns_all_not_supported() -> None:
    answer = (
        "Standard shipping is free on orders over $50 and takes 5 to 7 business days.\n"
        "Orders over $100 also include complimentary gift wrapping."
    )
    verdicts = check("   ", answer, judge=bundled_fake_judge())

    assert len(verdicts) == 2
    assert all(v.verdict == "not_supported" for v in verdicts)
    assert all(v.evidence_quote is None for v in verdicts)


# --- Rendering ---


@pytest.mark.parametrize("fmt", ["pretty", "table", "text", "json"])
def test_render_all_formats_on_mixed_example(fmt: str) -> None:
    case_dir = EXAMPLES_DIR / "mixed"
    policy = (case_dir / "policy.md").read_text(encoding="utf-8")
    answer = (case_dir / "answer.txt").read_text(encoding="utf-8")
    verdicts = check(policy, answer, judge=bundled_fake_judge())

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    render(verdicts, fmt, console)
    output = buf.getvalue()
    normalized = _extract_rendered_text(output, fmt)

    for item in verdicts:
        assert _norm_ws(item.claim) in normalized
        if fmt == "json":
            assert item.verdict in output
        else:
            _, _, label = VERDICT_STYLES[item.verdict]
            assert label in normalized

    if fmt == "json":
        parsed = json.loads(output)
        assert len(parsed["verdicts"]) == 4
        assert parsed["summary"] == {
            "supported": 2,
            "partially_supported": 1,
            "not_supported": 1,
        }
        assert parsed["rag_summary"] == {
            "green": 2,
            "amber": 1,
            "red": 1,
        }

    if fmt == "text":
        assert not ANSI_RE.search(output)


def test_render_escapes_square_brackets_in_claims() -> None:
    verdicts = [
        ClaimVerdict(
            claim="Members in [tier-1] receive free returns.",
            verdict="not_supported",
            rag="red",
            evidence_quote=None,
            reason="No [tier-1] program exists in the policy.",
            confidence=0.85,
        )
    ]
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    render(verdicts, "pretty", console)
    assert "[tier-1]" in buf.getvalue()


# --- RAG assignment & Decisions API integration ---


def test_assign_rag_thresholds() -> None:
    assert assign_rag("supported", 0.92) == "green"
    assert assign_rag("supported", 0.80) == "green"
    assert assign_rag("supported", 0.65) == "amber"
    assert assign_rag("partially_supported", 0.95) == "amber"
    assert assign_rag("not_supported", 0.95) == "red"


def test_decisions_api_classification_and_batched_reasoning() -> None:
    from grounded.judge import LangChainJudge
    from grounded.models import ClaimReason, ReasonList

    class _MockDecisions:
        def create(self, *, model, input, questions):  # noqa: A002
            assert model == "gemini-decision-1"
            assert "claim_0" in questions and "claim_1" in questions
            return SimpleNamespace(
                answers={
                    "claim_0": SimpleNamespace(
                        choice="supported",
                        confidence=0.94,
                        probabilities={
                            "supported": 0.94,
                            "partially_supported": 0.04,
                            "unsupported": 0.02,
                        },
                    ),
                    "claim_1": SimpleNamespace(
                        choice="unsupported",
                        confidence=0.91,
                        probabilities={
                            "supported": 0.03,
                            "partially_supported": 0.06,
                            "unsupported": 0.91,
                        },
                    ),
                }
            )

    class _MockReasonChain:
        def invoke(self, _payload):
            return ReasonList(
                items=[
                    ClaimReason(
                        claim_index=0,
                        evidence_quote="Standard shipping is free on orders over $50.",
                        reason="The policy explicitly states free standard shipping over $50.",
                    ),
                    ClaimReason(
                        claim_index=1,
                        evidence_quote=None,
                        reason="The policy never mentions free gift wrapping.",
                    ),
                ]
            )

    judge = object.__new__(LangChainJudge)
    judge.decision_model = "gemini-decision-1"
    judge._genai_client = SimpleNamespace(decisions=_MockDecisions())
    judge._reason_chain = _MockReasonChain()

    doc = "Standard shipping is free on orders over $50."
    claims_with_passages = [
        ("Standard shipping is free on orders over $50.", [doc]),
        ("Orders include free gift wrapping.", [doc]),
    ]
    statuses: list[str] = []
    results = judge.judge_claims(claims_with_passages, on_status=statuses.append)

    assert len(results) == 2
    assert any("Decisions API" in s for s in statuses)
    assert any("reasoning" in s.lower() for s in statuses)
    assert results[0].verdict == "supported"
    assert results[0].confidence == pytest.approx(0.94)
    assert results[0].probabilities == {
        "supported": 0.94,
        "partially_supported": 0.04,
        "unsupported": 0.02,
    }
    assert results[0].evidence_quote == "Standard shipping is free on orders over $50."
    assert results[1].verdict == "not_supported"
    assert results[1].confidence == pytest.approx(0.91)


def test_cli_judge_flag_without_value_defaults_to_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("grounded.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    buf = StringIO()
    err_buf = StringIO()
    code = main(
        [
            "--doc",
            str(EXAMPLES_DIR / "supported" / "policy.md"),
            "--answer",
            str(EXAMPLES_DIR / "supported" / "answer.txt"),
            "--judge",
        ],
        console=Console(file=buf, force_terminal=False, width=100),
        err_console=Console(file=err_buf, force_terminal=False, width=100),
    )
    assert code == 2
    assert "GOOGLE_API_KEY" in err_buf.getvalue()


# --- CLI exit codes ---


def test_cli_exit_code_supported_is_zero() -> None:
    buf = StringIO()
    err_buf = StringIO()
    code = main(
        [
            "--doc",
            str(EXAMPLES_DIR / "supported" / "policy.md"),
            "--answer",
            str(EXAMPLES_DIR / "supported" / "answer.txt"),
            "--judge",
            "fake",
            "--format",
            "text",
        ],
        console=Console(file=buf, force_terminal=False, width=100),
        err_console=Console(file=err_buf, force_terminal=False, width=100),
    )
    assert code == 0


def test_cli_exit_code_mixed_is_one() -> None:
    buf = StringIO()
    err_buf = StringIO()
    code = main(
        [
            "--doc",
            str(EXAMPLES_DIR / "mixed" / "policy.md"),
            "--answer",
            str(EXAMPLES_DIR / "mixed" / "answer.txt"),
            "--judge",
            "fake",
            "--format",
            "text",
        ],
        console=Console(file=buf, force_terminal=False, width=100),
        err_console=Console(file=err_buf, force_terminal=False, width=100),
    )
    assert code == 1


def test_cli_missing_api_key_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("grounded.cli.load_dotenv", lambda: False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    buf = StringIO()
    err_buf = StringIO()
    code = main(
        [
            "--doc",
            str(EXAMPLES_DIR / "supported" / "policy.md"),
            "--answer",
            str(EXAMPLES_DIR / "supported" / "answer.txt"),
            "--judge",
            "gemini",
        ],
        console=Console(file=buf, force_terminal=False, width=100),
        err_console=Console(file=err_buf, force_terminal=False, width=100),
    )
    assert code == 2
    assert "GOOGLE_API_KEY" in err_buf.getvalue()


# --- Optional live Gemini test ---


@pytest.mark.live
@pytest.mark.skipif(
    not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")),
    reason="Set GOOGLE_API_KEY or GEMINI_API_KEY to run live Gemini tests.",
)
def test_live_gemini_on_supported_example() -> None:
    if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    case_dir = EXAMPLES_DIR / "supported"
    policy = (case_dir / "policy.md").read_text(encoding="utf-8")
    answer = (case_dir / "answer.txt").read_text(encoding="utf-8")

    verdicts = check(policy, answer)

    assert len(verdicts) >= 1
    assert all(v.verdict == "supported" for v in verdicts)
