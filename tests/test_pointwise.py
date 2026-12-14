"""Unit tests for PointwiseJudge using a deterministic mocked StructuredLLMClient."""

from typing import TypeVar

from pydantic import BaseModel
import pytest

from rubric_judge.judges import PointwiseJudge
from rubric_judge.providers import StructuredLLMClient
from rubric_judge.schemas import (
    CriterionAnchor,
    EvalSample,
    PointwiseVerdict,
    Rubric,
    UsageMetadata,
)
from rubric_judge.telemetry import BudgetExceededError, TelemetryTracker

T = TypeVar("T", bound=BaseModel)


class MockPointwiseClient:
    """Deterministic mock implementing StructuredLLMClient for pointwise tests."""

    def __init__(self, verdict: PointwiseVerdict, usage: UsageMetadata | None = None) -> None:
        self.verdict = verdict
        self.usage = usage or UsageMetadata(
            model="gpt-4o-mini",
            input_tokens=150,
            output_tokens=40,
            latency_ms=18.5,
        )
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        self.calls.append((system_prompt, user_prompt, response_model))
        return self.verdict, self.usage  # type: ignore[return-value]


def _make_rubric() -> Rubric:
    return Rubric(
        name="Accuracy",
        description="Evaluates factual accuracy against the prompt and context.",
        scale_min=1,
        scale_max=5,
        pass_threshold=4.0,
        anchors=[
            CriterionAnchor(score=1, description="Completely inaccurate."),
            CriterionAnchor(score=3, description="Partially accurate with omissions."),
            CriterionAnchor(score=5, description="Completely accurate and well-supported."),
        ],
    )


@pytest.mark.asyncio
async def test_pointwise_judge_renders_rubric_and_omits_missing_reference_context() -> None:
    expected = PointwiseVerdict(
        step_by_step_reasoning="Correctly identifies Paris as the capital of France.",
        score=5,
        confidence="high",
    )
    client = MockPointwiseClient(expected)
    assert isinstance(client, StructuredLLMClient)

    judge = PointwiseJudge(client=client)
    rubric = _make_rubric()
    sample = EvalSample(
        id="s-1",
        prompt="What is the capital of France?",
        response="Paris is the capital of France.",
    )

    verdict = await judge.evaluate(sample, rubric)

    assert verdict == expected
    assert len(client.calls) == 1
    system_prompt, user_prompt, response_model = client.calls[0]
    assert response_model is PointwiseVerdict
    assert rubric.render_prompt() in system_prompt
    assert "What is the capital of France?" in user_prompt
    assert "Paris is the capital of France." in user_prompt
    assert "Reference Context" not in user_prompt


@pytest.mark.asyncio
async def test_pointwise_judge_includes_reference_context_when_present() -> None:
    expected = PointwiseVerdict(
        step_by_step_reasoning="Grounded in the provided excerpt.",
        score=4,
        confidence="medium",
    )
    client = MockPointwiseClient(expected)
    judge = PointwiseJudge(client=client)
    sample = EvalSample(
        id="s-2",
        prompt="Summarize the policy.",
        response="Returns are accepted within 30 days.",
        reference_context="Policy excerpt: Customers may return items within 30 days of purchase.",
    )

    verdict = await judge.evaluate(sample, _make_rubric())

    assert verdict.score == 4
    _, user_prompt, _ = client.calls[0]
    assert "Reference Context" in user_prompt
    assert "Customers may return items within 30 days of purchase." in user_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_score", [0, 6])
async def test_pointwise_judge_rejects_out_of_bounds_score_after_recording_telemetry(
    bad_score: int,
) -> None:
    bad_verdict = PointwiseVerdict(
        step_by_step_reasoning="Out-of-range test verdict.",
        score=bad_score,
        confidence="low",
    )
    client = MockPointwiseClient(bad_verdict)
    tracker = TelemetryTracker()
    judge = PointwiseJudge(client=client, telemetry=tracker)
    sample = EvalSample(id="s-bad", prompt="Prompt", response="Response")

    with pytest.raises(ValueError, match="outside rubric bounds"):
        await judge.evaluate(sample, _make_rubric())

    assert tracker.total_calls == 1
    assert tracker.total_input_tokens == 150
    assert tracker.total_output_tokens == 40


@pytest.mark.asyncio
async def test_pointwise_judge_records_telemetry_and_propagates_budget_error() -> None:
    verdict_ok = PointwiseVerdict(
        step_by_step_reasoning="Solid response.",
        score=5,
        confidence="high",
    )
    usage = UsageMetadata(
        model="gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=0,
        latency_ms=30.0,
    )
    client = MockPointwiseClient(verdict_ok, usage=usage)
    # gpt-4o-mini input is $0.15 / 1M; budget $0.20 allows 1 call ($0.15) and aborts on call 2 ($0.30)
    tracker = TelemetryTracker(max_budget_usd=0.20)
    judge = PointwiseJudge(client=client, telemetry=tracker)
    sample = EvalSample(id="s-budget", prompt="Q", response="A")
    rubric = _make_rubric()

    first = await judge.evaluate(sample, rubric)
    assert first.score == 5
    assert tracker.total_calls == 1
    assert tracker.total_cost_usd == pytest.approx(0.15)

    with pytest.raises(BudgetExceededError):
        await judge.evaluate(sample, rubric)
