from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["supported", "partially_supported", "not_supported"]
RagStatus = Literal["green", "amber", "red"]

GREEN_CONFIDENCE_THRESHOLD = 0.80


def assign_rag(
    verdict: Verdict,
    confidence: float,
    green_threshold: float = GREEN_CONFIDENCE_THRESHOLD,
) -> RagStatus:
    """Assign a RAG (Red/Amber/Green) status from verdict and calibrated probability."""
    if verdict == "supported":
        return "green" if confidence >= green_threshold else "amber"
    if verdict == "partially_supported":
        return "amber"
    return "red"


class ClaimList(BaseModel):
    claims: list[str] = Field(
        description="Atomic, self-contained factual claims extracted from the answer."
    )


class ClaimReason(BaseModel):
    claim_index: int = Field(description="0-based index of the claim.")
    evidence_quote: str | None = Field(
        default=None,
        description="Exact verbatim quote from the policy passages, or null if none.",
    )
    reason: str = Field(description="One short sentence explaining the verdict.")


class ReasonList(BaseModel):
    items: list[ClaimReason] = Field(
        description="One reasoning entry per claim, keyed by claim_index."
    )


class JudgeResult(BaseModel):
    verdict: Verdict
    evidence_quote: str | None = Field(
        default=None,
        description="Exact verbatim quote from the provided passages, or null if none.",
    )
    reason: str = Field(description="One short sentence explaining the verdict.")
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] | None = Field(
        default=None,
        description="Optional per-category calibrated probabilities from the Decisions API.",
    )


class ClaimVerdict(BaseModel):
    claim: str
    verdict: Verdict
    rag: RagStatus
    evidence_quote: str | None = None
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] | None = None
