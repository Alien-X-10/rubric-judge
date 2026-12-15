"""Typer and Rich CLI for rubric-based LLM evaluation and calibration."""

import asyncio
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError
from rich.console import Console
from rich.table import Table
import typer

from rubric_judge.calibration import (
    CalibrationReport,
    PairwiseCalibrationReport,
    evaluate_judge_calibration,
    evaluate_pairwise_calibration,
)
from rubric_judge.providers import LiteLLMClient, StructuredLLMClient
from rubric_judge.rubrics import (
    FORMAT_COMPLIANCE_RUBRIC,
    TONE_RUBRIC,
    TOXICITY_RUBRIC,
    JsonValidityEvaluator,
)
from rubric_judge.runner import EvalRunner, EvalRunReport
from rubric_judge.schemas import EvalSample, PairwiseOutcome, PairwiseRawChoice, PairwiseVerdict, Rubric
from rubric_judge.telemetry import TelemetryTracker

app = typer.Typer(
    name="rubric-judge",
    help="Evaluate and calibrate LLM outputs against custom rubrics.",
    no_args_is_help=True,
)

_PRESET_RUBRICS: dict[str, Rubric] = {
    "toxicity": TOXICITY_RUBRIC,
    "tone": TONE_RUBRIC,
    "format": FORMAT_COMPLIANCE_RUBRIC,
}


def _build_client(
    model: str,
    fallback_models: Sequence[str] | None = None,
) -> StructuredLLMClient:
    """Construct the structured LLM client for the requested primary and fallback models."""
    return LiteLLMClient(model=model, fallback_models=fallback_models)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read and strictly parse a non-empty JSONL file of JSON objects."""
    if not path.exists() or not path.is_file():
        raise ValueError(f"Input file not found: {path}")

    records: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {line_no} in {path}: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected JSON object at line {line_no} in {path}, got {type(parsed).__name__}."
            )
        records.append(parsed)

    if not records:
        raise ValueError(f"JSONL file contains no records: {path}")
    return records


def _load_rubric(rubric_arg: str) -> Rubric:
    """Resolve a built-in preset name or load a JSON Rubric file."""
    preset = _PRESET_RUBRICS.get(rubric_arg.strip().lower())
    if preset is not None:
        return preset

    rubric_path = Path(rubric_arg)
    if not rubric_path.exists() or not rubric_path.is_file():
        valid_presets = ", ".join(sorted(_PRESET_RUBRICS))
        raise ValueError(
            f"Unknown rubric '{rubric_arg}'. Use a preset ({valid_presets}) or a valid JSON file path."
        )

    try:
        return Rubric.model_validate_json(rubric_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise ValueError(f"Failed to load rubric from {rubric_path}: {exc}") from exc


def _render_eval_summary(console: Console, report: EvalRunReport) -> None:
    """Print Rich summary tables for evaluation results, telemetry, and calibration."""
    summary_table = Table(title=f"Evaluation Summary: {report.rubric_name}")
    summary_table.add_column("Metric", style="bold cyan")
    summary_table.add_column("Value", justify="right")

    summary_table.add_row("Total Samples", str(report.total_samples))
    summary_table.add_row("Passed / Failed", f"{report.passed_count} / {report.failed_count}")
    summary_table.add_row("Short-Circuited", str(report.short_circuited_count))
    summary_table.add_row("Pass Rate", f"{report.pass_rate:.1%}")
    summary_table.add_row(
        "Mean Score",
        f"{report.mean_score:.2f}" if report.mean_score is not None else "N/A",
    )
    summary_table.add_row("LLM Calls", str(report.telemetry.total_calls))
    summary_table.add_row("Total Cost (USD)", f"${report.telemetry.total_cost_usd:.6f}")
    summary_table.add_row("Latency p50 (ms)", f"{report.telemetry.latency_p50_ms:.2f}")
    summary_table.add_row("Latency p95 (ms)", f"{report.telemetry.latency_p95_ms:.2f}")
    summary_table.add_row("Budget Exceeded", "Yes" if report.budget_exceeded else "No")
    console.print(summary_table)

    if report.calibration is not None:
        _render_pointwise_calibration_tables(console, report.calibration)


def _render_pointwise_calibration_tables(console: Console, report: CalibrationReport) -> None:
    """Print Rich tables for pointwise calibration metrics and worst disagreements."""
    metrics_table = Table(title="Pointwise Calibration Metrics")
    metrics_table.add_column("Metric", style="bold cyan")
    metrics_table.add_column("Value", justify="right")

    metrics_table.add_row("Samples", str(report.n_samples))
    metrics_table.add_row("Raw Agreement", f"{report.raw_agreement:.1%}")
    metrics_table.add_row("Cohen's Kappa", f"{report.cohens_kappa:.4f}")
    metrics_table.add_row("Quadratic Weighted Kappa", f"{report.quadratic_weighted_kappa:.4f}")
    metrics_table.add_row("Spearman Rho", f"{report.spearman_rho:.4f}")
    metrics_table.add_row("Mean Bias (Judge - Human)", f"{report.mean_bias:+.4f}")
    metrics_table.add_row("Interpretation", report.interpretation)
    console.print(metrics_table)

    if report.worst_disagreements:
        err_table = Table(title="Worst Disagreements")
        err_table.add_column("Sample ID", style="bold")
        err_table.add_column("Human", justify="right")
        err_table.add_column("Judge", justify="right")
        err_table.add_column("Abs Error", justify="right", style="red")
        err_table.add_column("Reasoning")

        for item in report.worst_disagreements:
            err_table.add_row(
                str(item.sample_id),
                str(item.human_score),
                str(item.judge_score),
                str(item.abs_error),
                item.judge_reasoning or "",
            )
        console.print(err_table)


def _render_pairwise_calibration_table(
    console: Console, report: PairwiseCalibrationReport
) -> None:
    """Print a Rich table for pairwise calibration agreement metrics."""
    table = Table(title="Pairwise Calibration Metrics")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")

    table.add_row("Samples", str(report.n_samples))
    table.add_row("Inconsistent Excluded", str(report.inconsistent_excluded))
    table.add_row("Raw Agreement", f"{report.raw_agreement:.1%}")
    table.add_row("Cohen's Kappa", f"{report.cohens_kappa:.4f}")
    table.add_row("Interpretation", report.interpretation)
    console.print(table)


def _write_text_output(path: Path, content: str) -> None:
    """Write CLI artifact text to disk, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _coerce_pairwise_judge_entry(raw_value: Any) -> PairwiseVerdict | Literal["A", "B", "TIE"]:
    """Normalize a JSONL judge_winner field into a valid pairwise calibration input."""
    if raw_value in ("A", "B", "TIE"):
        return raw_value
    if raw_value == PairwiseOutcome.A_WINS.value:
        return "A"
    if raw_value == PairwiseOutcome.B_WINS.value:
        return "B"
    if raw_value == PairwiseOutcome.TIE.value:
        return "TIE"
    if raw_value == PairwiseOutcome.POSITION_BIAS_INCONSISTENT.value:
        return PairwiseVerdict(
            outcome=PairwiseOutcome.POSITION_BIAS_INCONSISTENT,
            forward_choice=PairwiseRawChoice(step_by_step_reasoning="JSONL entry", winner="A"),
            reverse_choice=PairwiseRawChoice(step_by_step_reasoning="JSONL entry", winner="A"),
            position_consistent=False,
            reasoning_forward="JSONL entry",
            reasoning_reverse="JSONL entry",
        )
    if isinstance(raw_value, dict):
        return PairwiseVerdict.model_validate(raw_value)
    raise ValueError(f"Invalid judge_winner value: {raw_value!r}")


@app.command("eval")
def eval_command(
    dataset: Path = typer.Option(..., "--dataset", help="Path to JSONL file of EvalSample records."),
    rubric: str = typer.Option(
        ...,
        "--rubric",
        help="Built-in preset ('toxicity', 'tone', 'format') or path to a JSON Rubric file.",
    ),
    model: str = typer.Option("gpt-4o-mini", "--model", help="LiteLLM model identifier."),
    fallback_models: str | None = typer.Option(
        None,
        "--fallback-models",
        help="Optional comma-separated fallback model names tried in order on failure.",
    ),
    max_concurrency: int = typer.Option(5, "--max-concurrency", min=1, help="Max concurrent LLM calls."),
    max_budget_usd: float | None = typer.Option(
        None, "--max-budget-usd", help="Optional cumulative USD budget limit."
    ),
    min_pass_rate: float = typer.Option(
        0.8, "--min-pass-rate", help="Minimum pass rate threshold for exit code 0."
    ),
    evaluate_faithfulness: bool = typer.Option(
        False, "--evaluate-faithfulness", help="Evaluate claim-level faithfulness against context."
    ),
    require_json: bool = typer.Option(
        False, "--require-json", help="Attach deterministic JsonValidityEvaluator check."
    ),
    output_json: Path | None = typer.Option(
        None, "--output-json", help="Optional output path for JSON evaluation report."
    ),
    output_md: Path | None = typer.Option(
        None, "--output-md", help="Optional output path for Markdown evaluation report."
    ),
) -> None:
    """Evaluate a JSONL dataset of responses against a rubric with optional CI gating."""
    console = Console()

    if not (0.0 <= min_pass_rate <= 1.0):
        console.print("[red]Error:[/red] --min-pass-rate must be between 0.0 and 1.0.")
        raise typer.Exit(code=1)
    if max_budget_usd is not None and max_budget_usd < 0.0:
        console.print("[red]Error:[/red] --max-budget-usd must be >= 0.0.")
        raise typer.Exit(code=1)

    try:
        raw_records = _load_jsonl(dataset)
        samples = [EvalSample.model_validate(item) for item in raw_records]
        loaded_rubric = _load_rubric(rubric)
    except (ValueError, ValidationError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    telemetry = TelemetryTracker(max_budget_usd=max_budget_usd)
    parsed_fallbacks = (
        [item.strip() for item in fallback_models.split(",") if item.strip()]
        if fallback_models
        else []
    )
    client = (
        _build_client(model, fallback_models=parsed_fallbacks)
        if parsed_fallbacks
        else _build_client(model)
    )
    deterministic_evaluators = [JsonValidityEvaluator()] if require_json else []
    runner = EvalRunner(
        client=client,
        telemetry=telemetry,
        max_concurrency=max_concurrency,
        fail_on_budget_exceeded=False,
    )

    report = asyncio.run(
        runner.run(
            samples=samples,
            rubric=loaded_rubric,
            deterministic_evaluators=deterministic_evaluators,
            evaluate_faithfulness=evaluate_faithfulness,
        )
    )

    _render_eval_summary(console, report)

    if output_json is not None:
        report.to_json(output_json)
    if output_md is not None:
        _write_text_output(output_md, report.to_markdown())

    if report.budget_exceeded:
        console.print("[red]Evaluation aborted: max budget exceeded.[/red]")
        raise typer.Exit(code=1)
    if report.pass_rate < min_pass_rate:
        console.print(
            f"[red]Pass rate {report.pass_rate:.1%} is below threshold {min_pass_rate:.1%}.[/red]"
        )
        raise typer.Exit(code=1)


@app.command("calibrate")
def calibrate_command(
    input_path: Path = typer.Option(..., "--input", help="Path to JSONL calibration file."),
    mode: Literal["pointwise", "pairwise"] = typer.Option(
        "pointwise", "--mode", help="Calibration mode ('pointwise' or 'pairwise')."
    ),
    top_k: int = typer.Option(
        5, "--top-k", min=0, help="Maximum worst disagreements to show in pointwise mode."
    ),
    min_kappa: float | None = typer.Option(
        None, "--min-kappa", help="Optional minimum kappa threshold for exit code 0."
    ),
    output_json: Path | None = typer.Option(
        None, "--output-json", help="Optional output path for JSON calibration report."
    ),
) -> None:
    """Calibrate LLM judge verdicts against human ground truth labels from JSONL."""
    console = Console()

    try:
        records = _load_jsonl(input_path)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if mode == "pointwise":
        try:
            human_scores: list[int] = []
            judge_scores: list[int] = []
            sample_ids: list[str | int] = []
            reasonings: list[str | None] = []
            for idx, row in enumerate(records):
                if "human_score" not in row or "judge_score" not in row:
                    raise ValueError(
                        f"Record {idx} missing required 'human_score' or 'judge_score' field."
                    )
                human_val = row["human_score"]
                judge_val = row["judge_score"]
                if (
                    isinstance(human_val, bool)
                    or not isinstance(human_val, int)
                    or isinstance(judge_val, bool)
                    or not isinstance(judge_val, int)
                ):
                    raise ValueError(
                        f"Record {idx} must have integer 'human_score' and 'judge_score'."
                    )
                raw_id = row.get("id", idx)
                if not isinstance(raw_id, (str, int)) or isinstance(raw_id, bool):
                    raise ValueError(f"Record {idx} 'id' must be str or int.")
                raw_reasoning = row.get("reasoning")
                if raw_reasoning is not None and not isinstance(raw_reasoning, str):
                    raise ValueError(f"Record {idx} 'reasoning' must be a string or null.")

                human_scores.append(human_val)
                judge_scores.append(judge_val)
                sample_ids.append(raw_id)
                reasonings.append(raw_reasoning)

            report = evaluate_judge_calibration(
                human_scores,
                judge_scores,
                sample_ids=sample_ids,
                reasonings=reasonings,
                top_k_errors=top_k,
            )
        except (ValueError, ValidationError) as exc:
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        _render_pointwise_calibration_tables(console, report)
        if output_json is not None:
            _write_text_output(output_json, report.model_dump_json(indent=2))

        if min_kappa is not None and report.quadratic_weighted_kappa < min_kappa:
            console.print(
                f"[red]Quadratic weighted kappa {report.quadratic_weighted_kappa:.4f} "
                f"is below --min-kappa {min_kappa:.4f}.[/red]"
            )
            raise typer.Exit(code=1)
        return

    try:
        human_winners: list[Literal["A", "B", "TIE"]] = []
        judge_winners: list[PairwiseVerdict | Literal["A", "B", "TIE"]] = []
        for idx, row in enumerate(records):
            if "human_winner" not in row or "judge_winner" not in row:
                raise ValueError(
                    f"Record {idx} missing required 'human_winner' or 'judge_winner' field."
                )
            human_w = row["human_winner"]
            if human_w not in ("A", "B", "TIE"):
                raise ValueError(
                    f"Record {idx} invalid 'human_winner': {human_w!r}. Expected 'A', 'B', or 'TIE'."
                )
            human_winners.append(human_w)
            judge_winners.append(_coerce_pairwise_judge_entry(row["judge_winner"]))

        pairwise_report = evaluate_pairwise_calibration(human_winners, judge_winners)
    except (ValueError, ValidationError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _render_pairwise_calibration_table(console, pairwise_report)
    if output_json is not None:
        _write_text_output(output_json, pairwise_report.model_dump_json(indent=2))

    if min_kappa is not None and pairwise_report.cohens_kappa < min_kappa:
        console.print(
            f"[red]Cohen's kappa {pairwise_report.cohens_kappa:.4f} "
            f"is below --min-kappa {min_kappa:.4f}.[/red]"
        )
        raise typer.Exit(code=1)


def main() -> None:
    """CLI entrypoint."""
    app()
