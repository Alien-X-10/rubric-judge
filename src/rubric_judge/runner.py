"""Async batch evaluation runner combining deterministic checks, LLM judges, telemetry, and calibration."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, Field

from rubric_judge.calibration import CalibrationReport, evaluate_judge_calibration
from rubric_judge.judges.pointwise import PointwiseJudge
from rubric_judge.providers import StructuredLLMClient
from rubric_judge.rubrics.deterministic import DeterministicEvaluator, DeterministicResult
from rubric_judge.rubrics.presets import FaithfulnessEvaluator, FaithfulnessReport
from rubric_judge.schemas import EvalSample, PointwiseVerdict, Rubric, StrictBaseModel, UsageMetadata
from rubric_judge.telemetry import BudgetExceededError, TelemetrySummary, TelemetryTracker

T = TypeVar("T", bound=BaseModel)


class SampleEvalResult(StrictBaseModel):
    """Per-sample evaluation output across deterministic checks, pointwise judge, and faithfulness."""

    sample_id: str
    deterministic_results: list[DeterministicResult] = Field(default_factory=list)
    short_circuited: bool = False
    verdict: PointwiseVerdict | None = None
    faithfulness: FaithfulnessReport | None = None
    passed: bool
    error: str | None = None


class EvalRunReport(StrictBaseModel):
    """Aggregated evaluation run report with serialization and Markdown formatting."""

    rubric_name: str
    total_samples: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    short_circuited_count: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    mean_score: float | None = None
    results: list[SampleEvalResult]
    telemetry: TelemetrySummary
    calibration: CalibrationReport | None = None
    budget_exceeded: bool = False

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize the report to formatted JSON and optionally write it to disk."""
        payload = self.model_dump_json(indent=2)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload, encoding="utf-8")
        return payload

    def to_markdown(self) -> str:
        """Render a Markdown summary table covering metrics, telemetry, calibration, and samples."""
        mean_score_str = f"{self.mean_score:.2f}" if self.mean_score is not None else "N/A"
        lines = [
            f"# Evaluation Report: {self.rubric_name}",
            "",
            "## Summary",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total Samples | {self.total_samples} |",
            f"| Passed | {self.passed_count} |",
            f"| Failed | {self.failed_count} |",
            f"| Short-Circuited | {self.short_circuited_count} |",
            f"| Pass Rate | {self.pass_rate:.1%} |",
            f"| Mean Score | {mean_score_str} |",
            f"| Budget Exceeded | {'Yes' if self.budget_exceeded else 'No'} |",
            "",
            "## Telemetry",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total LLM Calls | {self.telemetry.total_calls} |",
            f"| Input Tokens | {self.telemetry.total_input_tokens} |",
            f"| Output Tokens | {self.telemetry.total_output_tokens} |",
            f"| Total Cost (USD) | ${self.telemetry.total_cost_usd:.6f} |",
            f"| Latency p50 (ms) | {self.telemetry.latency_p50_ms:.2f} |",
            f"| Latency p95 (ms) | {self.telemetry.latency_p95_ms:.2f} |",
            f"| Latency p99 (ms) | {self.telemetry.latency_p99_ms:.2f} |",
        ]

        if self.calibration is not None:
            cal = self.calibration
            lines.extend(
                [
                    "",
                    "## Calibration",
                    "| Metric | Value |",
                    "| --- | --- |",
                    f"| Calibrated Samples | {cal.n_samples} |",
                    f"| Raw Agreement | {cal.raw_agreement:.1%} |",
                    f"| Cohen's Kappa | {cal.cohens_kappa:.4f} |",
                    f"| Quadratic Weighted Kappa | {cal.quadratic_weighted_kappa:.4f} |",
                    f"| Spearman Rho | {cal.spearman_rho:.4f} |",
                    f"| Mean Bias (Judge - Human) | {cal.mean_bias:+.4f} |",
                    f"| Interpretation | {cal.interpretation} |",
                ]
            )

        lines.extend(
            [
                "",
                "## Sample Breakdown",
                "| Sample ID | Passed | Short-Circuited | Score | Faithfulness | Deterministic | Error |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in self.results:
            safe_id = item.sample_id.replace("|", "\\|")
            score_str = str(item.verdict.score) if item.verdict is not None else "N/A"
            faith_str = (
                f"{item.faithfulness.faithfulness_score:.2f}"
                if item.faithfulness is not None
                else "N/A"
            )
            if item.deterministic_results:
                passed_det = sum(1 for det in item.deterministic_results if det.passed)
                det_str = f"{passed_det}/{len(item.deterministic_results)}"
            else:
                det_str = "N/A"
            err_str = item.error.replace("|", "\\|") if item.error is not None else ""
            lines.append(
                f"| {safe_id} | {'Yes' if item.passed else 'No'} | "
                f"{'Yes' if item.short_circuited else 'No'} | {score_str} | "
                f"{faith_str} | {det_str} | {err_str} |"
            )

        return "\n".join(lines)


class _SemaphoreClient:
    """Caps concurrent ``generate_structured`` calls and halts immediately once budget is exceeded."""

    def __init__(
        self,
        client: StructuredLLMClient,
        semaphore: asyncio.Semaphore,
        telemetry: TelemetryTracker,
    ) -> None:
        self._client = client
        self._semaphore = semaphore
        self._telemetry = telemetry

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        async with self._semaphore:
            if (
                self._telemetry.max_budget_usd is not None
                and self._telemetry.is_budget_exceeded
            ):
                raise BudgetExceededError(
                    self._telemetry.total_cost_usd,
                    self._telemetry.max_budget_usd,
                )
            return await self._client.generate_structured(
                system_prompt, user_prompt, response_model
            )


class EvalRunner:
    """Orchestrates deterministic-first gating, concurrent LLM judging, telemetry, and calibration."""

    def __init__(
        self,
        client: StructuredLLMClient,
        telemetry: TelemetryTracker | None = None,
        max_concurrency: int = 5,
        short_circuit_on_deterministic_fail: bool = True,
        fail_on_budget_exceeded: bool = True,
        faithfulness_threshold: float = 0.8,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1.")
        if not (0.0 <= faithfulness_threshold <= 1.0):
            raise ValueError("faithfulness_threshold must be within [0.0, 1.0].")

        self.client = client
        self.telemetry = telemetry if telemetry is not None else TelemetryTracker()
        self.max_concurrency = max_concurrency
        self.short_circuit_on_deterministic_fail = short_circuit_on_deterministic_fail
        self.fail_on_budget_exceeded = fail_on_budget_exceeded
        self.faithfulness_threshold = faithfulness_threshold

    async def _evaluate_llm_sample(
        self,
        sample: EvalSample,
        rubric: Rubric,
        deterministic_results: list[DeterministicResult],
        pointwise_judge: PointwiseJudge,
        faithfulness_evaluator: FaithfulnessEvaluator | None,
    ) -> SampleEvalResult:
        """Run pointwise judging and optional faithfulness verification for one sample."""
        try:
            verdict = await pointwise_judge.evaluate(sample, rubric)
            faithfulness: FaithfulnessReport | None = None
            if faithfulness_evaluator is not None and sample.reference_context is not None:
                faithfulness = await faithfulness_evaluator.evaluate(
                    sample.response, sample.reference_context
                )
        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except Exception as exc:
            return SampleEvalResult(
                sample_id=sample.id,
                deterministic_results=deterministic_results,
                short_circuited=False,
                verdict=None,
                faithfulness=None,
                passed=False,
                error=str(exc),
            )

        det_ok = all(det.passed for det in deterministic_results)
        score_ok = verdict.score >= rubric.pass_threshold
        faith_ok = (
            faithfulness is None
            or faithfulness.faithfulness_score >= self.faithfulness_threshold
        )

        return SampleEvalResult(
            sample_id=sample.id,
            deterministic_results=deterministic_results,
            short_circuited=False,
            verdict=verdict,
            faithfulness=faithfulness,
            passed=det_ok and score_ok and faith_ok,
        )

    async def run(
        self,
        samples: Sequence[EvalSample],
        rubric: Rubric,
        deterministic_evaluators: Sequence[DeterministicEvaluator] | None = None,
        evaluate_faithfulness: bool = False,
    ) -> EvalRunReport:
        """Evaluate samples sequentially through deterministic gates, then concurrently via LLM."""
        evaluators = list(deterministic_evaluators or ())
        results_by_idx: dict[int, SampleEvalResult] = {}
        det_results_by_idx: dict[int, list[DeterministicResult]] = {}
        llm_indices: list[int] = []

        for idx, sample in enumerate(samples):
            det_results = [evaluator.evaluate(sample.response) for evaluator in evaluators]
            det_results_by_idx[idx] = det_results
            if self.short_circuit_on_deterministic_fail and any(not res.passed for res in det_results):
                results_by_idx[idx] = SampleEvalResult(
                    sample_id=sample.id,
                    deterministic_results=det_results,
                    short_circuited=True,
                    verdict=None,
                    faithfulness=None,
                    passed=False,
                )
            else:
                llm_indices.append(idx)

        budget_exceeded = False
        if llm_indices:
            semaphore = asyncio.Semaphore(self.max_concurrency)
            guarded_client = _SemaphoreClient(self.client, semaphore, self.telemetry)
            pointwise_judge = PointwiseJudge(guarded_client, self.telemetry)
            faithfulness_evaluator = (
                FaithfulnessEvaluator(guarded_client, self.telemetry)
                if evaluate_faithfulness
                else None
            )

            task_to_idx: dict[asyncio.Task[SampleEvalResult], int] = {
                asyncio.create_task(
                    self._evaluate_llm_sample(
                        samples[idx],
                        rubric,
                        det_results_by_idx[idx],
                        pointwise_judge,
                        faithfulness_evaluator,
                    )
                ): idx
                for idx in llm_indices
            }
            pending: set[asyncio.Task[SampleEvalResult]] = set(task_to_idx.keys())
            budget_error: BudgetExceededError | None = None

            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    idx = task_to_idx[task]
                    exc = task.exception()
                    if exc is None:
                        results_by_idx[idx] = task.result()
                    elif isinstance(exc, BudgetExceededError):
                        if budget_error is None:
                            budget_error = exc
                    else:
                        results_by_idx[idx] = SampleEvalResult(
                            sample_id=samples[idx].id,
                            deterministic_results=det_results_by_idx[idx],
                            short_circuited=False,
                            passed=False,
                            error=str(exc),
                        )

                if budget_error is not None:
                    for remaining_task in pending:
                        remaining_task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    if self.fail_on_budget_exceeded:
                        raise budget_error
                    budget_exceeded = True
                    break

        ordered_results = [
            results_by_idx[idx] for idx in range(len(samples)) if idx in results_by_idx
        ]

        total_samples = len(ordered_results)
        passed_count = sum(1 for item in ordered_results if item.passed)
        failed_count = total_samples - passed_count
        short_circuited_count = sum(1 for item in ordered_results if item.short_circuited)
        pass_rate = passed_count / total_samples if total_samples > 0 else 0.0

        verdict_scores = [
            item.verdict.score for item in ordered_results if item.verdict is not None
        ]
        mean_score = (
            sum(verdict_scores) / len(verdict_scores) if verdict_scores else None
        )

        cal_humans: list[int] = []
        cal_judges: list[int] = []
        cal_ids: list[str] = []
        cal_reasonings: list[str] = []
        for idx, sample in enumerate(samples):
            result = results_by_idx.get(idx)
            if (
                result is not None
                and result.verdict is not None
                and sample.human_score is not None
            ):
                cal_humans.append(sample.human_score)
                cal_judges.append(result.verdict.score)
                cal_ids.append(sample.id)
                cal_reasonings.append(result.verdict.step_by_step_reasoning)

        calibration = (
            evaluate_judge_calibration(
                cal_humans,
                cal_judges,
                sample_ids=cal_ids,
                reasonings=cal_reasonings,
            )
            if cal_humans
            else None
        )

        return EvalRunReport(
            rubric_name=rubric.name,
            total_samples=total_samples,
            passed_count=passed_count,
            failed_count=failed_count,
            short_circuited_count=short_circuited_count,
            pass_rate=pass_rate,
            mean_score=mean_score,
            results=ordered_results,
            telemetry=TelemetrySummary.model_validate(self.telemetry.summary()),
            calibration=calibration,
            budget_exceeded=budget_exceeded,
        )
