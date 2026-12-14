"""Unit tests for EvalRunner concurrency, short-circuiting, budget cancellation, and reporting."""

import asyncio
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel
import pytest

from rubric_judge import EvalRunner, EvalRunReport, SampleEvalResult
from rubric_judge.providers import StructuredLLMClient
from rubric_judge.rubrics import (
    ClaimVerification,
    ExtractedClaims,
    JsonValidityEvaluator,
)
from rubric_judge.schemas import (
    CriterionAnchor,
    EvalSample,
    PointwiseVerdict,
    Rubric,
    UsageMetadata,
)
from rubric_judge.telemetry import BudgetExceededError, TelemetryTracker

T = TypeVar("T", bound=BaseModel)


class MockRunnerClient:
    """Deterministic async mock tracking concurrency, delays, and per-sample outputs."""

    def __init__(
        self,
        *,
        scores_by_prompt: dict[str, int] | None = None,
        delays_by_prompt: dict[str, float] | None = None,
        claims_by_response: dict[str, list[str]] | None = None,
        verifications_by_claim: dict[str, ClaimVerification] | None = None,
        usage: UsageMetadata | None = None,
    ) -> None:
        self.scores_by_prompt = scores_by_prompt or {}
        self.delays_by_prompt = delays_by_prompt or {}
        self.claims_by_response = claims_by_response or {}
        self.verifications_by_claim = verifications_by_claim or {}
        self.usage = usage or UsageMetadata(
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=20,
            latency_ms=15.0,
        )
        self.calls: list[tuple[type[BaseModel], str]] = []
        self.active_calls = 0
        self.max_active_calls = 0

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        self.calls.append((response_model, user_prompt))
        try:
            for key, delay in self.delays_by_prompt.items():
                if key in user_prompt:
                    await asyncio.sleep(delay)
                    break

            if response_model is PointwiseVerdict:
                score = 5
                for key, val in self.scores_by_prompt.items():
                    if key in user_prompt:
                        score = val
                        break
                verdict = PointwiseVerdict(
                    step_by_step_reasoning=f"Assigned score {score} based on rubric.",
                    score=score,
                    confidence="high",
                )
                return verdict, self.usage  # type: ignore[return-value]

            if response_model is ExtractedClaims:
                claims: list[str] = []
                for key, val in self.claims_by_response.items():
                    if key in user_prompt:
                        claims = val
                        break
                return ExtractedClaims(claims=claims), self.usage  # type: ignore[return-value]

            if response_model is ClaimVerification:
                claim_text = user_prompt.split("## Claim\n", maxsplit=1)[1]
                verification = self.verifications_by_claim[claim_text]
                return verification, self.usage  # type: ignore[return-value]

            raise AssertionError(f"Unexpected response_model: {response_model}")
        finally:
            self.active_calls -= 1


def _make_rubric() -> Rubric:
    return Rubric(
        name="Quality",
        description="Evaluates response accuracy and clarity.",
        scale_min=1,
        scale_max=5,
        pass_threshold=4.0,
        anchors=[
            CriterionAnchor(score=1, description="Poor"),
            CriterionAnchor(score=4, description="Good"),
            CriterionAnchor(score=5, description="Excellent"),
        ],
    )


def test_runner_validates_init_params() -> None:
    client = MockRunnerClient()
    assert isinstance(client, StructuredLLMClient)

    with pytest.raises(ValueError):
        EvalRunner(client, max_concurrency=0)
    with pytest.raises(ValueError):
        EvalRunner(client, faithfulness_threshold=1.5)


@pytest.mark.asyncio
async def test_runner_short_circuits_on_deterministic_fail_without_llm_calls() -> None:
    client = MockRunnerClient()
    runner = EvalRunner(client=client, short_circuit_on_deterministic_fail=True)
    samples = [
        EvalSample(id="bad-json", prompt="Return JSON", response="not json at all"),
        EvalSample(id="good-json", prompt="Return JSON", response='{"ok": true}'),
    ]

    report = await runner.run(
        samples,
        _make_rubric(),
        deterministic_evaluators=[JsonValidityEvaluator(required_keys=["ok"])],
    )

    assert len(client.calls) == 1
    assert report.total_samples == 2
    assert report.short_circuited_count == 1
    assert report.passed_count == 1
    assert report.failed_count == 1
    assert report.pass_rate == pytest.approx(0.5)
    assert report.mean_score == pytest.approx(5.0)

    first, second = report.results
    assert first.sample_id == "bad-json"
    assert first.short_circuited is True
    assert first.passed is False
    assert first.verdict is None
    assert second.sample_id == "good-json"
    assert second.short_circuited is False
    assert second.passed is True
    assert second.verdict is not None


@pytest.mark.asyncio
async def test_runner_continues_llm_when_short_circuit_disabled() -> None:
    client = MockRunnerClient()
    runner = EvalRunner(client=client, short_circuit_on_deterministic_fail=False)
    samples = [EvalSample(id="s1", prompt="Return JSON", response="plain text")]

    report = await runner.run(
        samples,
        _make_rubric(),
        deterministic_evaluators=[JsonValidityEvaluator()],
    )

    assert len(client.calls) == 1
    assert report.short_circuited_count == 0
    assert report.results[0].verdict is not None
    assert report.results[0].passed is False


@pytest.mark.asyncio
async def test_runner_respects_max_concurrency_and_preserves_input_order() -> None:
    delays = {
        "prompt-0": 0.04,
        "prompt-1": 0.03,
        "prompt-2": 0.02,
        "prompt-3": 0.005,
        "prompt-4": 0.002,
        "prompt-5": 0.001,
    }
    client = MockRunnerClient(delays_by_prompt=delays)
    runner = EvalRunner(client=client, max_concurrency=2)
    samples = [
        EvalSample(id=f"id-{i}", prompt=f"prompt-{i}", response=f"resp-{i}")
        for i in range(6)
    ]

    report = await runner.run(samples, _make_rubric())

    assert client.max_active_calls == 2
    assert [res.sample_id for res in report.results] == [f"id-{i}" for i in range(6)]


@pytest.mark.asyncio
async def test_runner_faithfulness_threshold_and_optional_context() -> None:
    client = MockRunnerClient(
        scores_by_prompt={"p-pass": 5, "p-fail": 5, "p-noctx": 5},
        claims_by_response={
            "resp-pass": ["Claim A", "Claim B"],
            "resp-fail": ["Claim A", "Claim Bad"],
        },
        verifications_by_claim={
            "Claim A": ClaimVerification(step_by_step_reasoning="Supported", status="SUPPORTED"),
            "Claim B": ClaimVerification(step_by_step_reasoning="Supported", status="SUPPORTED"),
            "Claim Bad": ClaimVerification(
                step_by_step_reasoning="Contradicted", status="CONTRADICTED"
            ),
        },
    )
    runner = EvalRunner(client=client, faithfulness_threshold=0.8)
    samples = [
        EvalSample(id="s-pass", prompt="p-pass", response="resp-pass", reference_context="ctx"),
        EvalSample(id="s-fail", prompt="p-fail", response="resp-fail", reference_context="ctx"),
        EvalSample(id="s-noctx", prompt="p-noctx", response="resp-noctx", reference_context=None),
    ]

    report = await runner.run(samples, _make_rubric(), evaluate_faithfulness=True)

    r_pass, r_fail, r_noctx = report.results
    assert r_pass.passed is True
    assert r_pass.faithfulness is not None
    assert r_pass.faithfulness.faithfulness_score == pytest.approx(1.0)

    assert r_fail.passed is False
    assert r_fail.faithfulness is not None
    assert r_fail.faithfulness.faithfulness_score == pytest.approx(0.5)

    assert r_noctx.passed is True
    assert r_noctx.faithfulness is None
    assert report.passed_count == 2
    assert report.failed_count == 1


@pytest.mark.asyncio
async def test_runner_attaches_calibration_report_when_human_scores_present() -> None:
    client = MockRunnerClient(
        scores_by_prompt={"p0": 5, "p1": 4, "p2": 2, "p3": 1}
    )
    runner = EvalRunner(client=client)
    samples = [
        EvalSample(id="s0", prompt="p0", response="r0", human_score=5),
        EvalSample(id="s1", prompt="p1", response="r1", human_score=4),
        EvalSample(id="s2", prompt="p2", response="r2", human_score=1),
        EvalSample(id="s3", prompt="p3", response="r3", human_score=None),
    ]

    report = await runner.run(samples, _make_rubric())

    assert report.calibration is not None
    assert report.calibration.n_samples == 3
    assert report.calibration.mean_bias == pytest.approx(1 / 3)
    assert len(report.calibration.worst_disagreements) == 1
    assert report.calibration.worst_disagreements[0].sample_id == "s2"


@pytest.mark.asyncio
async def test_runner_cancels_pending_tasks_on_budget_exceeded() -> None:
    expensive_usage = UsageMetadata(
        model="gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=0,
        latency_ms=10.0,
    )
    delays = {f"p-{i}": 0.02 for i in range(6)}
    samples = [
        EvalSample(id=f"s-{i}", prompt=f"p-{i}", response=f"r-{i}")
        for i in range(6)
    ]

    # fail_on_budget_exceeded=True: $0.20 allows 1st call ($0.15), 2nd call ($0.30) triggers abort
    strict_client = MockRunnerClient(delays_by_prompt=delays, usage=expensive_usage)
    strict_runner = EvalRunner(
        client=strict_client,
        telemetry=TelemetryTracker(max_budget_usd=0.20),
        max_concurrency=1,
        fail_on_budget_exceeded=True,
    )
    with pytest.raises(BudgetExceededError):
        await strict_runner.run(samples, _make_rubric())
    assert len(strict_client.calls) == 2

    # fail_on_budget_exceeded=False: returns partial EvalRunReport with budget_exceeded=True
    lenient_client = MockRunnerClient(delays_by_prompt=delays, usage=expensive_usage)
    lenient_runner = EvalRunner(
        client=lenient_client,
        telemetry=TelemetryTracker(max_budget_usd=0.20),
        max_concurrency=1,
        fail_on_budget_exceeded=False,
    )
    partial_report = await lenient_runner.run(samples, _make_rubric())
    assert partial_report.budget_exceeded is True
    assert len(lenient_client.calls) == 2
    assert partial_report.total_samples == 1
    assert len(partial_report.results) == 1
    assert partial_report.results[0].sample_id == "s-0"


@pytest.mark.asyncio
async def test_runner_report_to_json_and_to_markdown(tmp_path: Path) -> None:
    client = MockRunnerClient(scores_by_prompt={"p0": 5, "p1": 2})
    runner = EvalRunner(client=client)
    samples = [
        EvalSample(id="s0", prompt="p0", response="r0", human_score=5),
        EvalSample(id="s1", prompt="p1", response="r1", human_score=1),
    ]

    report = await runner.run(samples, _make_rubric())
    out_file = tmp_path / "nested" / "report.json"
    json_str = report.to_json(out_file)

    assert out_file.exists()
    assert out_file.read_text(encoding="utf-8") == json_str
    round_trip = EvalRunReport.model_validate_json(json_str)
    assert round_trip == report

    md = report.to_markdown()
    assert "# Evaluation Report: Quality" in md
    assert "Pass Rate | 50.0%" in md
    assert "Mean Score | 3.50" in md
    assert "Total Cost (USD)" in md
    assert "## Calibration" in md
    assert "Cohen's Kappa" in md
    assert "| s0 |" in md
    assert "| s1 |" in md


@pytest.mark.asyncio
async def test_runner_empty_samples_and_sample_error_resilience() -> None:
    client = MockRunnerClient(scores_by_prompt={"bad": 99, "good": 5})
    runner = EvalRunner(client=client)

    empty_report = await runner.run([], _make_rubric())
    assert empty_report.total_samples == 0
    assert empty_report.pass_rate == 0.0
    assert empty_report.mean_score is None
    assert empty_report.calibration is None

    samples = [
        EvalSample(id="err-sample", prompt="bad", response="r0"),
        EvalSample(id="ok-sample", prompt="good", response="r1"),
    ]
    report = await runner.run(samples, _make_rubric())
    assert isinstance(report.results[0], SampleEvalResult)
    assert report.results[0].passed is False
    assert report.results[0].error is not None
    assert report.results[1].passed is True
