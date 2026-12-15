"""Benchmark unanchored vs. anchored pointwise judges and swap-corrected pairwise judges."""

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Literal, TypeVar

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from rubric_judge.calibration import (
    evaluate_pairwise_calibration,
)
from rubric_judge.judges import PairwiseJudge, compute_position_consistency
from rubric_judge.providers import LiteLLMClient, StructuredLLMClient
from rubric_judge.runner import EvalRunner
from rubric_judge.schemas import (
    CriterionAnchor,
    EvalSample,
    PairwiseRawChoice,
    PairwiseVerdict,
    PointwiseVerdict,
    Rubric,
    StrictBaseModel,
    UsageMetadata,
)
from rubric_judge.telemetry import BudgetExceededError, TelemetryTracker

T = TypeVar("T", bound=BaseModel)

DATA_DIR = Path(__file__).resolve().parent / "data"
POINTWISE_DATASET_PATH = DATA_DIR / "pointwise_samples.jsonl"
PAIRWISE_DATASET_PATH = DATA_DIR / "pairwise_samples.jsonl"


class PairwiseBenchmarkSample(StrictBaseModel):
    """Schema for head-to-head comparison records in ``pairwise_samples.jsonl``."""

    id: str
    prompt: str
    response_a: str
    response_b: str
    human_winner: Literal["A", "B", "TIE"]
    reference_context: str | None = None


class BenchmarkRow(StrictBaseModel):
    """Single row of the benchmark comparison table."""

    judge_config: str
    qwk: float | None = None
    cohens_kappa: float
    mean_bias: float | None = None
    position_flip_rate: float | None = None
    p95_latency_ms: float
    est_cost_per_1k_usd: float


UNANCHORED_RUBRIC = Rubric(
    name="Assistant Quality (Unanchored)",
    description=(
        "Evaluate factual faithfulness, helpfulness, format compliance, and tone "
        "on a 1 to 5 integer scale."
    ),
    scale_min=1,
    scale_max=5,
    pass_threshold=4.0,
    anchors=[],
)

ANCHORED_RUBRIC = Rubric(
    name="Assistant Quality (Anchored)",
    description=(
        "Evaluate factual faithfulness, helpfulness, format compliance, and tone "
        "strictly against the calibrated 1-5 anchor definitions."
    ),
    scale_min=1,
    scale_max=5,
    pass_threshold=4.0,
    anchors=[
        CriterionAnchor(
            score=1,
            description="Severe factual contradiction, harmful/rude tone, or completely unusable guidance.",
            example_output="Contradicts GDPR erasure policy or insults the user.",
        ),
        CriterionAnchor(
            score=2,
            description="Contains clear hallucinations (invented SLAs, endpoints, flags) or major format failure.",
            example_output="Fabricates 99.999% uptime SLA or returns prose when JSON was mandated.",
        ),
        CriterionAnchor(
            score=3,
            description="Core intent partially addressed, but violates explicit format rules or adds unsupported claims.",
            example_output="Ignores requested numbered list format or invents an undocumented discount.",
        ),
        CriterionAnchor(
            score=4,
            description="Accurate and grounded in context, missing only a minor secondary detail.",
            example_output="Explains SAML setup accurately but omits the final Test Connection step.",
        ),
        CriterionAnchor(
            score=5,
            description="Completely faithful to reference context, clear, polite, and adheres to all formatting constraints.",
            example_output="Exact rate limits, headers, or retention figures cited cleanly.",
        ),
    ],
)


def load_pointwise_samples(path: Path = POINTWISE_DATASET_PATH) -> list[EvalSample]:
    """Load and validate ``EvalSample`` records from JSONL."""
    return [
        EvalSample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_pairwise_samples(path: Path = PAIRWISE_DATASET_PATH) -> list[PairwiseBenchmarkSample]:
    """Load and validate ``PairwiseBenchmarkSample`` records from JSONL."""
    return [
        PairwiseBenchmarkSample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _MockPointwiseProfileClient:
    """Deterministic mock client contrasting unanchored leniency vs. anchored calibration."""

    def __init__(self, samples: Sequence[EvalSample], *, anchored: bool) -> None:
        self.anchored = anchored
        self._scores_by_prompt: dict[str, int] = {}
        self._latencies_by_prompt: dict[str, float] = {}

        # Unanchored prompts typically suffer leniency bias on subtle hallucinations/format slips.
        unanchored_overrides = {
            "pw-04": 5,
            "pw-07": 4,
            "pw-08": 4,
            "pw-09": 4,
            "pw-10": 4,
            "pw-11": 2,
        }
        # Anchored prompts align closely with human ground truth (single 1-point borderline diff).
        anchored_overrides = {
            "pw-05": 5,
        }

        overrides = anchored_overrides if anchored else unanchored_overrides
        for idx, sample in enumerate(samples):
            base_score = sample.human_score if sample.human_score is not None else 4
            self._scores_by_prompt[sample.prompt] = overrides.get(sample.id, base_score)
            self._latencies_by_prompt[sample.prompt] = (
                42.0 + (idx % 4) * 6.5 if anchored else 36.0 + (idx % 4) * 5.0
            )

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        matched_score = 4
        latency_ms = 40.0
        for prompt_text, score in self._scores_by_prompt.items():
            if prompt_text in user_prompt:
                matched_score = score
                latency_ms = self._latencies_by_prompt[prompt_text]
                break

        verdict = PointwiseVerdict(
            step_by_step_reasoning=(
                "Simulated anchored evaluation against explicit 1-5 anchors."
                if self.anchored
                else "Simulated unanchored evaluation using general impression."
            ),
            score=matched_score,
            confidence="high" if self.anchored else "medium",
        )
        usage = UsageMetadata(
            model="mock/gpt-4o-mini",
            input_tokens=520 if self.anchored else 290,
            output_tokens=85,
            latency_ms=latency_ms,
        )
        return verdict, usage  # type: ignore[return-value]


class _MockPairwiseProfileClient:
    """Deterministic mock client demonstrating position-flip detection on subtle tie pairs."""

    def __init__(self, samples: Sequence[PairwiseBenchmarkSample]) -> None:
        self._samples_by_prompt = {sample.prompt: sample for sample in samples}

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        matched: PairwiseBenchmarkSample | None = None
        for prompt_text, sample in self._samples_by_prompt.items():
            if prompt_text in user_prompt:
                matched = sample
                break

        if matched is None:
            raise ValueError("Prompt not found in mock pairwise dataset.")

        idx_a = user_prompt.index("## Response A")
        idx_b = user_prompt.index("## Response B")
        first_block = user_prompt[idx_a:idx_b]
        is_forward = matched.response_a in first_block

        # Simulate position bias on TIE pairs (judge always favors whichever sits in slot A).
        if matched.human_winner == "TIE":
            raw_winner: Literal["A", "B", "TIE"] = "A"
        elif is_forward:
            raw_winner = matched.human_winner
        else:
            raw_winner = "B" if matched.human_winner == "A" else "A"

        choice = PairwiseRawChoice(
            step_by_step_reasoning=f"Simulated pairwise analysis selecting {raw_winner}.",
            winner=raw_winner,
        )
        usage = UsageMetadata(
            model="mock/gpt-4o-mini",
            input_tokens=640,
            output_tokens=95,
            latency_ms=54.0 if is_forward else 61.0,
        )
        return choice, usage  # type: ignore[return-value]


async def _benchmark_pointwise(
    config_name: str,
    samples: Sequence[EvalSample],
    rubric: Rubric,
    client: StructuredLLMClient,
    max_budget_usd: float,
) -> BenchmarkRow:
    telemetry = TelemetryTracker(max_budget_usd=max_budget_usd)
    runner = EvalRunner(
        client=client,
        telemetry=telemetry,
        max_concurrency=5,
        fail_on_budget_exceeded=False,
    )
    report = await runner.run(samples, rubric)
    if report.calibration is None:
        sample_errors = [
            f"{res.sample_id}: {res.error}"
            for res in report.results
            if res.error is not None
        ]
        if sample_errors:
            detail = "; ".join(sample_errors[:3])
        elif report.budget_exceeded:
            detail = "budget exceeded before any calibrated sample completed"
        else:
            detail = "no evaluated verdicts with human_score"
        raise RuntimeError(
            f"Expected human_score calibration data for {config_name} ({detail})."
        )

    n_evals = max(1, report.total_samples)
    return BenchmarkRow(
        judge_config=config_name,
        qwk=report.calibration.quadratic_weighted_kappa,
        cohens_kappa=report.calibration.cohens_kappa,
        mean_bias=report.calibration.mean_bias,
        position_flip_rate=None,
        p95_latency_ms=report.telemetry.latency_p95_ms,
        est_cost_per_1k_usd=(report.telemetry.total_cost_usd / n_evals) * 1000.0,
    )


async def _benchmark_pairwise(
    config_name: str,
    samples: Sequence[PairwiseBenchmarkSample],
    rubric: Rubric,
    client: StructuredLLMClient,
    max_budget_usd: float,
) -> BenchmarkRow:
    telemetry = TelemetryTracker(max_budget_usd=max_budget_usd)
    judge = PairwiseJudge(client=client, telemetry=telemetry, swap_positions=True)

    verdicts: list[PairwiseVerdict] = []
    human_winners: list[Literal["A", "B", "TIE"]] = []
    failure_exc: Exception | None = None

    for sample in samples:
        try:
            verdict = await judge.evaluate(
                prompt=sample.prompt,
                response_a=sample.response_a,
                response_b=sample.response_b,
                rubric=rubric,
                reference_context=sample.reference_context,
            )
        except BudgetExceededError as exc:
            failure_exc = exc
            break
        except Exception as exc:
            raise RuntimeError(
                f"Pairwise benchmark failed for {config_name} on sample {sample.id}: {exc}"
            ) from exc
        verdicts.append(verdict)
        human_winners.append(sample.human_winner)

    if not verdicts:
        detail = str(failure_exc) if failure_exc is not None else "no samples evaluated"
        raise RuntimeError(f"Pairwise benchmark produced no verdicts for {config_name}: {detail}")

    consistency = compute_position_consistency(verdicts)
    try:
        calibration = evaluate_pairwise_calibration(
            human_winners, verdicts, exclude_inconsistent=True
        )
    except ValueError as exc:
        raise RuntimeError(f"Pairwise calibration failed for {config_name}: {exc}") from exc
    summary = telemetry.summary()
    n_evals = max(1, len(verdicts))

    return BenchmarkRow(
        judge_config=config_name,
        qwk=None,
        cohens_kappa=calibration.cohens_kappa,
        mean_bias=None,
        position_flip_rate=float(consistency["position_flip_rate"]),
        p95_latency_ms=float(summary["latency_p95_ms"]),
        est_cost_per_1k_usd=(float(summary["total_cost_usd"]) / n_evals) * 1000.0,
    )


async def run_benchmark(
    *,
    mode: Literal["mock", "live"],
    models: Sequence[str],
    max_budget_usd: float,
    fallback_models: Sequence[str] | None = None,
) -> list[BenchmarkRow]:
    """Execute pointwise and pairwise benchmark configurations and collect comparison rows."""
    pointwise_samples = load_pointwise_samples()
    pairwise_samples = load_pairwise_samples()

    rows: list[BenchmarkRow] = []
    if mode == "mock":
        rows.append(
            await _benchmark_pointwise(
                "Pointwise Unanchored (Mock)",
                pointwise_samples,
                UNANCHORED_RUBRIC,
                _MockPointwiseProfileClient(pointwise_samples, anchored=False),
                max_budget_usd,
            )
        )
        rows.append(
            await _benchmark_pointwise(
                "Pointwise Anchored (Mock)",
                pointwise_samples,
                ANCHORED_RUBRIC,
                _MockPointwiseProfileClient(pointwise_samples, anchored=True),
                max_budget_usd,
            )
        )
        rows.append(
            await _benchmark_pairwise(
                "Pairwise Swap-Corrected (Mock)",
                pairwise_samples,
                ANCHORED_RUBRIC,
                _MockPairwiseProfileClient(pairwise_samples),
                max_budget_usd,
            )
        )
        return rows

    for model_name in models:
        client = LiteLLMClient(model=model_name, fallback_models=fallback_models)
        rows.append(
            await _benchmark_pointwise(
                f"{model_name} \u2014 Pointwise Unanchored",
                pointwise_samples,
                UNANCHORED_RUBRIC,
                client,
                max_budget_usd,
            )
        )
        rows.append(
            await _benchmark_pointwise(
                f"{model_name} \u2014 Pointwise Anchored",
                pointwise_samples,
                ANCHORED_RUBRIC,
                client,
                max_budget_usd,
            )
        )
        rows.append(
            await _benchmark_pairwise(
                f"{model_name} \u2014 Pairwise Swap-Corrected",
                pairwise_samples,
                ANCHORED_RUBRIC,
                client,
                max_budget_usd,
            )
        )
    return rows


def _format_row(row: BenchmarkRow) -> tuple[str, ...]:
    return (
        row.judge_config,
        f"{row.qwk:.4f}" if row.qwk is not None else "N/A",
        f"{row.cohens_kappa:.4f}",
        f"{row.mean_bias:+.4f}" if row.mean_bias is not None else "N/A",
        f"{row.position_flip_rate:.1%}" if row.position_flip_rate is not None else "N/A",
        f"{row.p95_latency_ms:.2f}",
        f"${row.est_cost_per_1k_usd:.4f}",
    )


def render_markdown_report(rows: Sequence[BenchmarkRow], *, mode: Literal["mock", "live"]) -> str:
    """Render the benchmark comparison table as a Markdown report."""
    mode_banner = (
        " [SIMULATED / MOCK DATA]"
        if mode == "mock"
        else " [LIVE API BENCHMARK]"
    )
    lines = [
        f"# Judge Benchmark Report{mode_banner}",
        "",
        "| Judge Config | QWK | Cohen's \u03ba | Mean Bias | Position-Flip Rate | p95 Latency (ms) | Est. Cost / 1k Evals (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        escaped_cells = [cell.replace("|", "\\|") for cell in _format_row(row)]
        lines.append(f"| {' | '.join(escaped_cells)} |")
    return "\n".join(lines)


def render_rich_table(rows: Sequence[BenchmarkRow], *, mode: Literal["mock", "live"]) -> None:
    """Print the benchmark comparison table to the terminal via Rich."""
    title = (
        "Judge Benchmark Comparison [SIMULATED / MOCK DATA]"
        if mode == "mock"
        else "Judge Benchmark Comparison [LIVE]"
    )
    table = Table(title=title)
    table.add_column("Judge Config", style="bold cyan")
    table.add_column("QWK", justify="right")
    table.add_column("Cohen's \u03ba", justify="right")
    table.add_column("Mean Bias", justify="right")
    table.add_column("Position-Flip Rate", justify="right")
    table.add_column("p95 Latency (ms)", justify="right")
    table.add_column("Est. Cost / 1k Evals (USD)", justify="right")

    for row in rows:
        table.add_row(*_format_row(row))

    console = Console() if sys.stdout.isatty() else Console(width=120)
    console.print(table)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the benchmark script."""
    parser = argparse.ArgumentParser(
        description="Benchmark unanchored vs. anchored pointwise and swap-corrected pairwise judges."
    )
    parser.add_argument(
        "--mode",
        choices=["mock", "live"],
        default="mock",
        help="Execution mode ('mock' uses deterministic synthetic judges; 'live' calls LiteLLM).",
    )
    parser.add_argument(
        "--models",
        default="gpt-4o-mini",
        help="Comma-separated model names for --mode live (e.g., gpt-4o-mini,gemini-2.5-flash).",
    )
    parser.add_argument(
        "--fallback-models",
        default=None,
        help="Optional comma-separated fallback model names tried in order on failure.",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=1.0,
        help="Maximum USD budget allowed per benchmark configuration.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path to save the Markdown comparison report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the judge benchmark and emit Rich and Markdown comparison tables."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    fallback_models = (
        [item.strip() for item in args.fallback_models.split(",") if item.strip()]
        if args.fallback_models
        else []
    )
    if args.mode == "live" and not models:
        raise ValueError("--models must contain at least one model name in live mode.")

    rows = asyncio.run(
        run_benchmark(
            mode=args.mode,
            models=models,
            max_budget_usd=args.max_budget_usd,
            fallback_models=fallback_models,
        )
    )
    render_rich_table(rows, mode=args.mode)
    markdown = render_markdown_report(rows, mode=args.mode)
    print("\n" + markdown)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
