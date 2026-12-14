"""Unit tests for PairwiseJudge position-bias correction and consistency metrics."""

import asyncio
from typing import Literal, TypeVar

from pydantic import BaseModel
import pytest

from rubric_judge.judges import PairwiseJudge, compute_position_consistency
from rubric_judge.providers import StructuredLLMClient
from rubric_judge.schemas import (
    CriterionAnchor,
    PairwiseOutcome,
    PairwiseRawChoice,
    PairwiseVerdict,
    Rubric,
    UsageMetadata,
)
from rubric_judge.telemetry import BudgetExceededError, TelemetryTracker

T = TypeVar("T", bound=BaseModel)


class MockPairwiseClient:
    """Deterministic mock implementing StructuredLLMClient keyed by prompt presentation order."""

    def __init__(
        self,
        *,
        forward_winner: Literal["A", "B", "TIE"],
        reverse_winner: Literal["A", "B", "TIE"] = "TIE",
        response_a_marker: str = "CANDIDATE_ALPHA",
        response_b_marker: str = "CANDIDATE_BETA",
        usage: UsageMetadata | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.forward_winner = forward_winner
        self.reverse_winner = reverse_winner
        self.response_a_marker = response_a_marker
        self.response_b_marker = response_b_marker
        self.usage = usage or UsageMetadata(
            model="gpt-4o-mini",
            input_tokens=200,
            output_tokens=50,
            latency_ms=25.0,
        )
        self.delay_seconds = delay_seconds
        self.calls: list[tuple[str, str, type[BaseModel]]] = []
        self.active_calls = 0
        self.max_concurrent_calls = 0

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        self.calls.append((system_prompt, user_prompt, response_model))
        self.active_calls += 1
        self.max_concurrent_calls = max(self.max_concurrent_calls, self.active_calls)
        try:
            if self.delay_seconds > 0:
                await asyncio.sleep(self.delay_seconds)
        finally:
            self.active_calls -= 1

        idx_a = user_prompt.index("## Response A")
        idx_b = user_prompt.index("## Response B")
        first_section = user_prompt[idx_a:idx_b]
        is_forward = self.response_a_marker in first_section

        if is_forward:
            choice = PairwiseRawChoice(
                step_by_step_reasoning=f"Forward evaluation selected {self.forward_winner}.",
                winner=self.forward_winner,
            )
        else:
            choice = PairwiseRawChoice(
                step_by_step_reasoning=f"Reverse evaluation selected {self.reverse_winner}.",
                winner=self.reverse_winner,
            )

        return choice, self.usage  # type: ignore[return-value]


def _make_rubric() -> Rubric:
    return Rubric(
        name="Helpfulness",
        description="Compares completeness and clarity of two candidate responses.",
        scale_min=1,
        scale_max=5,
        anchors=[
            CriterionAnchor(score=1, description="Unhelpful or incorrect."),
            CriterionAnchor(score=5, description="Clear, complete, and accurate."),
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("forward_winner", "reverse_winner", "expected_outcome"),
    [
        ("A", "B", PairwiseOutcome.A_WINS),
        ("B", "A", PairwiseOutcome.B_WINS),
        ("TIE", "TIE", PairwiseOutcome.TIE),
    ],
)
async def test_pairwise_judge_consistent_outcomes_and_concurrency(
    forward_winner: Literal["A", "B", "TIE"],
    reverse_winner: Literal["A", "B", "TIE"],
    expected_outcome: PairwiseOutcome,
) -> None:
    client = MockPairwiseClient(
        forward_winner=forward_winner,
        reverse_winner=reverse_winner,
        delay_seconds=0.01,
    )
    assert isinstance(client, StructuredLLMClient)

    judge = PairwiseJudge(client=client)
    assert judge.swap_positions is True

    verdict = await judge.evaluate(
        prompt="Explain binary search.",
        response_a="CANDIDATE_ALPHA: Binary search halves a sorted array.",
        response_b="CANDIDATE_BETA: Binary search checks elements randomly.",
        rubric=_make_rubric(),
        reference_context="Ref: O(log n) divide-and-conquer on sorted arrays.",
    )

    assert verdict.outcome is expected_outcome
    assert verdict.position_consistent is True
    assert verdict.forward_choice.winner == forward_winner
    assert verdict.reverse_choice is not None
    assert verdict.reverse_choice.winner == reverse_winner
    assert "Forward evaluation" in verdict.reasoning_forward
    assert verdict.reasoning_reverse is not None
    assert "Reverse evaluation" in verdict.reasoning_reverse
    assert len(client.calls) == 2
    assert client.max_concurrent_calls == 2
    assert all("Ref: O(log n)" in user_prompt for _, user_prompt, _ in client.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("forward_winner", "reverse_winner"),
    [
        ("A", "A"),
        ("B", "B"),
        ("A", "TIE"),
        ("TIE", "B"),
    ],
)
async def test_pairwise_judge_detects_position_bias_inconsistency(
    forward_winner: Literal["A", "B", "TIE"],
    reverse_winner: Literal["A", "B", "TIE"],
) -> None:
    client = MockPairwiseClient(
        forward_winner=forward_winner,
        reverse_winner=reverse_winner,
    )
    judge = PairwiseJudge(client=client)

    verdict = await judge.evaluate(
        prompt="Compare answers.",
        response_a="CANDIDATE_ALPHA response",
        response_b="CANDIDATE_BETA response",
        rubric=_make_rubric(),
    )

    assert verdict.outcome is PairwiseOutcome.POSITION_BIAS_INCONSISTENT
    assert verdict.position_consistent is False
    assert verdict.reverse_choice is not None


@pytest.mark.asyncio
async def test_pairwise_judge_without_position_swapping() -> None:
    client = MockPairwiseClient(forward_winner="A", reverse_winner="A")
    tracker = TelemetryTracker()
    judge = PairwiseJudge(client=client, telemetry=tracker, swap_positions=False)

    verdict = await judge.evaluate(
        prompt="Compare answers.",
        response_a="CANDIDATE_ALPHA response",
        response_b="CANDIDATE_BETA response",
        rubric=_make_rubric(),
    )

    assert verdict.outcome is PairwiseOutcome.A_WINS
    assert verdict.position_consistent is True
    assert verdict.reverse_choice is None
    assert verdict.reasoning_reverse is None
    assert len(client.calls) == 1
    assert tracker.total_calls == 1


@pytest.mark.asyncio
async def test_pairwise_judge_records_double_call_telemetry_and_budget_guardrail() -> None:
    usage = UsageMetadata(
        model="gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=0,
        latency_ms=40.0,
    )
    client = MockPairwiseClient(forward_winner="A", reverse_winner="B", usage=usage)

    # Budget allows 2 calls ($0.30 total)
    tracker = TelemetryTracker(max_budget_usd=0.35)
    judge = PairwiseJudge(client=client, telemetry=tracker)
    verdict = await judge.evaluate(
        prompt="Q",
        response_a="CANDIDATE_ALPHA",
        response_b="CANDIDATE_BETA",
        rubric=_make_rubric(),
    )
    assert verdict.outcome is PairwiseOutcome.A_WINS
    assert tracker.total_calls == 2
    assert tracker.total_input_tokens == 2_000_000
    assert tracker.total_cost_usd == pytest.approx(0.30)

    # Tight budget ($0.20) aborts cleanly on the second recorded call of the pair ($0.30 > $0.20)
    tight_tracker = TelemetryTracker(max_budget_usd=0.20)
    tight_judge = PairwiseJudge(client=client, telemetry=tight_tracker)
    with pytest.raises(BudgetExceededError):
        await tight_judge.evaluate(
            prompt="Q",
            response_a="CANDIDATE_ALPHA",
            response_b="CANDIDATE_BETA",
            rubric=_make_rubric(),
        )


def test_compute_position_consistency_empty_and_mixed_verdicts() -> None:
    assert compute_position_consistency([]) == {
        "total": 0,
        "consistent": 0,
        "inconsistent": 0,
        "consistency_rate": 0.0,
        "position_flip_rate": 0.0,
    }

    fwd = PairwiseRawChoice(step_by_step_reasoning="Fwd", winner="A")
    rev_consistent = PairwiseRawChoice(step_by_step_reasoning="Rev", winner="B")
    rev_flipped = PairwiseRawChoice(step_by_step_reasoning="Rev", winner="A")

    verdicts = [
        PairwiseVerdict(
            outcome=PairwiseOutcome.A_WINS,
            forward_choice=fwd,
            reverse_choice=rev_consistent,
            position_consistent=True,
            reasoning_forward="Fwd",
            reasoning_reverse="Rev",
        ),
        PairwiseVerdict(
            outcome=PairwiseOutcome.B_WINS,
            forward_choice=PairwiseRawChoice(step_by_step_reasoning="Fwd", winner="B"),
            reverse_choice=PairwiseRawChoice(step_by_step_reasoning="Rev", winner="A"),
            position_consistent=True,
            reasoning_forward="Fwd",
            reasoning_reverse="Rev",
        ),
        PairwiseVerdict(
            outcome=PairwiseOutcome.TIE,
            forward_choice=PairwiseRawChoice(step_by_step_reasoning="Fwd", winner="TIE"),
            reverse_choice=PairwiseRawChoice(step_by_step_reasoning="Rev", winner="TIE"),
            position_consistent=True,
            reasoning_forward="Fwd",
            reasoning_reverse="Rev",
        ),
        PairwiseVerdict(
            outcome=PairwiseOutcome.POSITION_BIAS_INCONSISTENT,
            forward_choice=fwd,
            reverse_choice=rev_flipped,
            position_consistent=False,
            reasoning_forward="Fwd",
            reasoning_reverse="Rev",
        ),
    ]

    stats = compute_position_consistency(verdicts)
    assert stats["total"] == 4
    assert stats["consistent"] == 3
    assert stats["inconsistent"] == 1
    assert stats["consistency_rate"] == pytest.approx(0.75)
    assert stats["position_flip_rate"] == pytest.approx(0.25)
