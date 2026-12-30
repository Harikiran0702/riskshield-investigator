"""The case file the agent writes, and the analyst's review of it."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Recommendation = Literal["BLOCK", "ALLOW", "ESCALATE"]
# What actually happens to the payment. ESCALATE is only a recommendation: it hands the case
# to an analyst, who must then block or allow it.
FinalDecision = Literal["BLOCK", "ALLOW"]
EVIDENCE_SOURCES = Literal[
    "get_customer_history", "find_similar_cases", "explain_score", "check_merchant"
]


class EvidenceItem(BaseModel):
    """One factual claim and the tool result it came from."""

    claim: str = Field(description="A single factual statement taken from a tool result.")
    source: EVIDENCE_SOURCES = Field(description="The tool whose result supports the claim.")
    direction: Literal["risk", "mitigating", "neutral"] = Field(
        description="Whether the fact points towards fraud, away from it, or neither."
    )


class CaseFile(BaseModel):
    """An analyst-ready case file. Submitted by calling the submit_case_file tool."""

    summary: str = Field(
        description="Two to four sentences an analyst can read in 20 seconds: what happened, "
        "what is unusual and what is normal for this customer."
    )
    evidence: list[EvidenceItem] = Field(
        min_length=3,
        description="The facts behind the recommendation, each tied to one tool.",
    )
    recommendation: Recommendation = Field(
        description="BLOCK if the evidence points clearly to fraud, ALLOW if it points "
        "clearly to a legitimate purchase, ESCALATE if it is mixed or incomplete."
    )
    confidence: float = Field(ge=0, le=1, description="How sure you are, from 0 to 1.")
    rationale: str = Field(description="One or two sentences on why this recommendation.")


class Review(BaseModel):
    """An analyst's decision on a case file."""

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"analyst": "a.khan", "action": "approve"},
                {
                    "analyst": "a.khan",
                    "action": "override",
                    "final_decision": "ALLOW",
                    "note": "Customer confirmed the purchase by phone.",
                },
            ]
        }
    }

    analyst: str = Field(min_length=1, max_length=80)
    action: Literal["approve", "override"]
    final_decision: FinalDecision | None = None
    note: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _override_needs_decision_and_note(self) -> "Review":
        if self.action == "override" and (self.final_decision is None or not self.note.strip()):
            raise ValueError("An override needs a final_decision and a note explaining it")
        if self.action == "approve" and self.final_decision is not None:
            raise ValueError("final_decision is only set when overriding")
        return self


def review_problem(recommendation: str, review: Review) -> str | None:
    """Why this review cannot close a case with this recommendation, or None if it can."""
    if review.action == "approve" and recommendation == "ESCALATE":
        return (
            "This case was escalated, so the analyst must decide it: send action 'override' "
            "with final_decision BLOCK or ALLOW and a note."
        )
    return None
