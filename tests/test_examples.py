"""Unit tests validating example datasets and the mock judge benchmark script."""

import asyncio
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

from pydantic import BaseModel, ConfigDict
import pytest

from rubric_judge.schemas import EvalSample

REPO_ROOT = Path(__file__).resolve().parents[1]
POINTWISE_PATH = REPO_ROOT / "examples" / "data" / "pointwise_samples.jsonl"
PAIRWISE_PATH = REPO_ROOT / "examples" / "data" / "pairwise_samples.jsonl"
BENCHMARK_SCRIPT = REPO_ROOT / "examples" / "benchmark_judges.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_judges", BENCHMARK_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def test_benchmark_surfaces_underlying_api_errors_instead_of_hiding_them() -> None:
    bm = _load_benchmark_module()

    class FailingClient:
        async def generate_structured(self, system_prompt, user_prompt, response_model):
            raise RuntimeError("401 Invalid API key for provider")

    samples = [
        EvalSample(
            id="s1",
            prompt="p1",
            response="r1",
            reference_context="ctx",
            human_score=5,
        )
    ]
    with pytest.raises(RuntimeError, match="401 Invalid API key for provider"):
        asyncio.run(
            bm._benchmark_pointwise(
                "Failing Pointwise",
                samples,
                bm.ANCHORED_RUBRIC,
                FailingClient(),
                1.0,
            )
        )

    pw_samples = [
        bm.PairwiseBenchmarkSample(
            id="p1",
            prompt="q1",
            response_a="a",
            response_b="b",
            human_winner="A",
        )
    ]
    with pytest.raises(RuntimeError, match="401 Invalid API key for provider"):
        asyncio.run(
            bm._benchmark_pairwise(
                "Failing Pairwise",
                pw_samples,
                bm.ANCHORED_RUBRIC,
                FailingClient(),
                1.0,
            )
        )


def test_benchmark_markdown_table_escapes_pipes_and_preserves_column_counts() -> None:
    bm = _load_benchmark_module()
    rows = [
        bm.BenchmarkRow(
            judge_config="gemini/gemini-3.5-flash-lite \u2014 Pointwise Unanchored",
            qwk=0.8615,
            cohens_kappa=0.3739,
            mean_bias=-0.25,
            position_flip_rate=None,
            p95_latency_ms=6207.20,
            est_cost_per_1k_usd=0.3642,
        ),
        bm.BenchmarkRow(
            judge_config="custom | model-with-pipe",
            qwk=None,
            cohens_kappa=1.0,
            mean_bias=None,
            position_flip_rate=0.10,
            p95_latency_ms=120.5,
            est_cost_per_1k_usd=0.50,
        ),
    ]

    markdown = bm.render_markdown_report(rows, mode="live")
    table_lines = [line for line in markdown.splitlines() if line.startswith("|")]
    assert len(table_lines) == 4  # header + separator + 2 data rows

    header_pipes = len(re.findall(r"(?<!\\)\|", table_lines[0]))
    assert header_pipes == 8  # 7 columns -> 8 unescaped pipe delimiters
    for line in table_lines:
        assert len(re.findall(r"(?<!\\)\|", line)) == header_pipes

    assert "custom \\| model-with-pipe" in markdown
