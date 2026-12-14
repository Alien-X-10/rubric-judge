"""Unit tests validating example datasets and the mock judge benchmark script."""

from pathlib import Path
import subprocess
import sys

from pydantic import BaseModel, ConfigDict

from rubric_judge.schemas import EvalSample

REPO_ROOT = Path(__file__).resolve().parents[1]
POINTWISE_PATH = REPO_ROOT / "examples" / "data" / "pointwise_samples.jsonl"
PAIRWISE_PATH = REPO_ROOT / "examples" / "data" / "pairwise_samples.jsonl"
BENCHMARK_SCRIPT = REPO_ROOT / "examples" / "benchmark_judges.py"


class _PairwiseRowSchema(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    id: str
    prompt: str
    response_a: str
    response_b: str
    human_winner: str
    reference_context: str | None = None


def test_pointwise_example_dataset_validates_cleanly() -> None:
    lines = [ln for ln in POINTWISE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12

    samples = [EvalSample.model_validate_json(line) for line in lines]
    scores = {sample.human_score for sample in samples}
    assert scores == {1, 2, 3, 4, 5}
    assert all(sample.reference_context is not None for sample in samples)


def test_pairwise_example_dataset_validates_cleanly() -> None:
    lines = [ln for ln in PAIRWISE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 10

    records = [_PairwiseRowSchema.model_validate_json(line) for line in lines]
    winners = {record.human_winner for record in records}
    assert winners == {"A", "B", "TIE"}


def test_benchmark_judges_mock_mode_writes_markdown_report(tmp_path: Path) -> None:
    out_md = tmp_path / "benchmark_report.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--mode",
            "mock",
            "--output-md",
            str(out_md),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert out_md.exists()

    markdown = out_md.read_text(encoding="utf-8")
    assert len(markdown.strip()) > 0
    assert "SIMULATED / MOCK DATA" in markdown

    required_columns = [
        "Judge Config",
        "QWK",
        "Cohen's \u03ba",
        "Mean Bias",
        "Position-Flip Rate",
        "p95 Latency (ms)",
        "Est. Cost / 1k Evals (USD)",
    ]
    for column in required_columns:
        assert column in markdown

    assert "Pointwise Unanchored (Mock)" in markdown
    assert "Pointwise Anchored (Mock)" in markdown
    assert "Pairwise Swap-Corrected (Mock)" in markdown
    assert "20.0%" in markdown
