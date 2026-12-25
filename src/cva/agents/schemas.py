"""Structured Pydantic contracts for Investigator, Checker, and Writer agents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CitedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(description="Concise factual claim grounded strictly in cited source_ids.")
    source_ids: list[str] = Field(
        min_length=1,
        description="One or more exact source IDs from the evidence bundle (e.g. REV:123, FDA:F-1).",
    )


class InvestigatorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="Concise summary of what the evidence shows.")
    hypotheses: list[CitedClaim] = Field(
        default_factory=list,
        description="Likely root causes, each citing valid REV:/FDA: source IDs.",
    )
    recall_assessment: str = Field(
        description=(
            "Explicit assessment of openFDA recalls. Never claim a contextual_only recall "
            "applies to this product."
        )
    )
    claims_recall_applies: bool = Field(
        description="True ONLY if a verified matched recall applies to this exact product."
    )
    evidence_sufficient: bool = Field(
        description="False if sample size or clarity is too weak to conclude a likely cause."
    )


class CheckerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["pass", "revise", "insufficient_evidence"]
    issues: list[str] = Field(default_factory=list)
    challenged_claims: list[str] = Field(default_factory=list)
    guidance: str = Field(default="")


class WriterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["action_recommended", "insufficient_evidence"]
    headline: str
    recommended_action: str
    owner_team: str = Field(
        description="Suggested team (e.g. Quality Assurance, Supply Chain, Packaging, None)."
    )
    urgency: Literal["low", "medium", "high", "critical"]
    cited_sources: list[str] = Field(default_factory=list)
    rationale: str
    caveats: list[str] = Field(default_factory=list)
