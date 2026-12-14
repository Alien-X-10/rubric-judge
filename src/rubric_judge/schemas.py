"""Strict Pydantic v2 schemas for rubrics, samples, judge verdicts, and usage metadata."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictBaseModel(BaseModel):
    """Base model enforcing strict type validation and forbidding extra fields."""

    model_config = ConfigDict(strict=True, extra="forbid")


class CriterionAnchor(StrictBaseModel):
    """Concrete anchor defining expectations for a specific integer rubric score."""

    score: int
    description: str
    example_output: str | None = None


class Rubric(StrictBaseModel):
    """Evaluation rubric with scale bounds, concrete score anchors, and prompt rendering."""

    name: str
    description: str
    scale_min: int = 1
    scale_max: int = 5
    anchors: list[CriterionAnchor]
    pass_threshold: float = 4.0

    @model_validator(mode="after")
    def _validate_scale_and_anchors(self) -> "Rubric":
        if self.scale_min >= self.scale_max:
            raise ValueError(
                f"scale_min ({self.scale_min}) must be strictly less than scale_max ({self.scale_max})."
            )
        for anchor in self.anchors:
            if not (self.scale_min <= anchor.score <= self.scale_max):
                raise ValueError(
                    f"Anchor score {anchor.score} falls outside [{self.scale_min}, {self.scale_max}]."
                )
        if "pass_threshold" in self.model_fields_set and not (
            self.scale_min <= self.pass_threshold <= self.scale_max
        ):
            raise ValueError(
                f"pass_threshold ({self.pass_threshold}) must be within [{self.scale_min}, {self.scale_max}]."
            )
        return self

    def render_prompt(self) -> str:
        """Render the rubric and its sorted scoring anchors into an LLM-ready prompt block."""
        lines = [
            f"### Rubric: {self.name}",
            f"Description: {self.description}",
            f"Scale: {self.scale_min} to {self.scale_max} (integers)",
            "Scoring Anchors:",
        ]
        for anchor in sorted(self.anchors, key=lambda item: item.score):
            lines.append(f"- Score {anchor.score}: {anchor.description}")
            if anchor.example_output is not None:
                lines.append(f"  Example: {anchor.example_output}")
        return "\n".join(lines)


class EvalSample(StrictBaseModel):
    """Single evaluation sample containing prompt, model response, and optional ground truth."""

    id: str
    prompt: str
    response: str
    reference_context: str | None = None
    human_score: int | None = None


class PointwiseVerdict(StrictBaseModel):
    """Pointwise judge verdict with reasoning declared before score for structured generation."""

    step_by_step_reasoning: str = Field(
        description="Step-by-step evaluation against rubric anchors before assigning a score."
    )
    score: int = Field(
        description="Integer score assigned according to the rubric scale."
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="Confidence level in the assigned score."
    )


class PairwiseRawChoice(StrictBaseModel):
    """Single-pass pairwise comparison output with reasoning declared before winner."""

    step_by_step_reasoning: str = Field(
        description="Step-by-step comparison of response A and response B before choosing a winner."
    )
    winner: Literal["A", "B", "TIE"] = Field(
        description="Preferred response label for this ordering, or TIE."
    )


class PairwiseOutcome(str, Enum):
    """Normalized outcome of a pairwise evaluation after position-bias checking."""

    A_WINS = "A_WINS"
    B_WINS = "B_WINS"
    TIE = "TIE"
    POSITION_BIAS_INCONSISTENT = "POSITION_BIAS_INCONSISTENT"


class PairwiseVerdict(StrictBaseModel):
    """Final pairwise verdict combining forward and optional swapped-position evaluations."""

    outcome: PairwiseOutcome
    forward_choice: PairwiseRawChoice
    reverse_choice: PairwiseRawChoice | None = None
    position_consistent: bool
    reasoning_forward: str
    reasoning_reverse: str | None = None


class UsageMetadata(StrictBaseModel):
    """Token consumption and latency telemetry recorded for a single LLM call."""

    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
