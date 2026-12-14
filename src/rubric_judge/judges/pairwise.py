"""Pairwise rubric-based LLM judge with concurrent position-bias correction."""

import asyncio
from typing import Any

from pydantic import Field

from rubric_judge.providers import StructuredLLMClient
from rubric_judge.schemas import (
    PairwiseOutcome,
    PairwiseRawChoice,
    PairwiseVerdict,
    Rubric,
    StrictBaseModel,
)
from rubric_judge.telemetry import TelemetryTracker

_DIRECT_OUTCOME_MAP: dict[str, PairwiseOutcome] = {
    "A": PairwiseOutcome.A_WINS,
    "B": PairwiseOutcome.B_WINS,
    "TIE": PairwiseOutcome.TIE,
}

_REVERSE_NORMALIZE_MAP: dict[str, str] = {
    "A": "B",
    "B": "A",
    "TIE": "TIE",
}


class PositionConsistencyStats(StrictBaseModel):
    """Summary metrics for position-bias consistency across pairwise verdicts."""

    total: int = Field(ge=0)
    consistent: int = Field(ge=0)
    inconsistent: int = Field(ge=0)
    consistency_rate: float = Field(ge=0.0, le=1.0)
    position_flip_rate: float = Field(ge=0.0, le=1.0)


def _build_pairwise_system_prompt(rubric: Rubric) -> str:
    """Construct the system prompt instructing unbiased pairwise rubric comparison."""
    return (
        "You are an impartial, deterministic pairwise evaluation judge.\n"
        "Compare Response A and Response B strictly against the rubric below.\n"
        "First write clear step-by-step reasoning analyzing both responses against the rubric "
        "anchors, then select winner as 'A', 'B', or 'TIE'.\n"
        "Judge purely on rubric quality; do not favor either position or reward unnecessary length.\n\n"
        f"{rubric.render_prompt()}"
    )


def _build_pairwise_user_prompt(
    prompt: str,
    first_response: str,
    second_response: str,
    reference_context: str | None = None,
) -> str:
    """Construct the pairwise comparison prompt for a specific (A, B) presentation order."""
    sections = [f"## Prompt\n{prompt}"]
    if reference_context is not None:
        sections.append(f"## Reference Context\n{reference_context}")
    sections.append(f"## Response A\n{first_response}")
    sections.append(f"## Response B\n{second_response}")
    return "\n\n".join(sections)


class PairwiseJudge:
    """Compares two candidate responses against a ``Rubric`` with optional position swapping."""

    def __init__(
        self,
        client: StructuredLLMClient,
        telemetry: TelemetryTracker | None = None,
        swap_positions: bool = True,
    ) -> None:
        self.client = client
        self.telemetry = telemetry
        self.swap_positions = swap_positions

    async def evaluate(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        rubric: Rubric,
        reference_context: str | None = None,
    ) -> PairwiseVerdict:
        """Compare ``response_a`` and ``response_b`` against ``rubric``, checking position bias."""
        system_prompt = _build_pairwise_system_prompt(rubric)
        forward_user_prompt = _build_pairwise_user_prompt(
            prompt, response_a, response_b, reference_context
        )

        if not self.swap_positions:
            forward_choice, forward_usage = await self.client.generate_structured(
                system_prompt, forward_user_prompt, PairwiseRawChoice
            )
            if self.telemetry is not None:
                self.telemetry.record(forward_usage)

            return PairwiseVerdict(
                outcome=_DIRECT_OUTCOME_MAP[forward_choice.winner],
                forward_choice=forward_choice,
                reverse_choice=None,
                position_consistent=True,
                reasoning_forward=forward_choice.step_by_step_reasoning,
                reasoning_reverse=None,
            )

        reverse_user_prompt = _build_pairwise_user_prompt(
            prompt, response_b, response_a, reference_context
        )

        (forward_choice, forward_usage), (reverse_choice, reverse_usage) = await asyncio.gather(
            self.client.generate_structured(
                system_prompt, forward_user_prompt, PairwiseRawChoice
            ),
            self.client.generate_structured(
                system_prompt, reverse_user_prompt, PairwiseRawChoice
            ),
        )

        if self.telemetry is not None:
            self.telemetry.record(forward_usage)
            self.telemetry.record(reverse_usage)

        normalized_forward = forward_choice.winner
        normalized_reverse = _REVERSE_NORMALIZE_MAP[reverse_choice.winner]

        if normalized_forward == normalized_reverse:
            outcome = _DIRECT_OUTCOME_MAP[normalized_forward]
            position_consistent = True
        else:
            outcome = PairwiseOutcome.POSITION_BIAS_INCONSISTENT
            position_consistent = False

        return PairwiseVerdict(
            outcome=outcome,
            forward_choice=forward_choice,
            reverse_choice=reverse_choice,
            position_consistent=position_consistent,
            reasoning_forward=forward_choice.step_by_step_reasoning,
            reasoning_reverse=reverse_choice.step_by_step_reasoning,
        )


def compute_position_consistency(verdicts: list[PairwiseVerdict]) -> dict[str, Any]:
    """Compute position consistency and flip rates across a list of pairwise verdicts."""
    total = len(verdicts)
    if total == 0:
        stats = PositionConsistencyStats(
            total=0,
            consistent=0,
            inconsistent=0,
            consistency_rate=0.0,
            position_flip_rate=0.0,
        )
        return stats.model_dump()

    inconsistent = sum(
        1
        for verdict in verdicts
        if (not verdict.position_consistent)
        or verdict.outcome is PairwiseOutcome.POSITION_BIAS_INCONSISTENT
    )
    consistent = total - inconsistent
    stats = PositionConsistencyStats(
        total=total,
        consistent=consistent,
        inconsistent=inconsistent,
        consistency_rate=consistent / total,
        position_flip_rate=inconsistent / total,
    )
    return stats.model_dump()
