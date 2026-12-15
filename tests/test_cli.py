"""Unit tests for the Typer + Rich CLI using CliRunner and mocked LLM clients."""

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel
import pytest
from typer.testing import CliRunner

import rubric_judge.cli as cli_module
from rubric_judge.calibration import CalibrationReport, PairwiseCalibrationReport
from rubric_judge.runner import EvalRunReport
from rubric_judge.schemas import CriterionAnchor, PointwiseVerdict, Rubric, UsageMetadata

T = TypeVar("T", bound=BaseModel)

runner = CliRunner()


class MockCLIClient:
    """Deterministic mocked StructuredLLMClient for CLI tests."""

    def __init__(
        self,
        scores_by_prompt: dict[str, int] | None = None,
        *,
        usage: UsageMetadata | None = None,
    ) -> None:
        self.scores_by_prompt = scores_by_prompt or {}
        self.usage = usage or UsageMetadata(
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=20,
            latency_ms=12.0,
        )
        self.calls: list[str] = []

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, UsageMetadata]:
        self.calls.append(user_prompt)
        score = 5
        for key, val in self.scores_by_prompt.items():
            if key in user_prompt:
                score = val
                break
        verdict = PointwiseVerdict(
            step_by_step_reasoning=f"Evaluated with score {score}.",
            score=score,
            confidence="high",
        )
        return verdict, self.usage  # type: ignore[return-value]


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_cli_help_shows_subcommands() -> None:
    result = runner.invoke(cli_module.app, ["--help"])
    assert result.exit_code == 0
    assert "eval" in result.output
    assert "calibrate" in result.output


def test_cli_eval_passing_run_with_preset_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_jsonl(
        tmp_path / "samples.jsonl",
        [
            {"id": "s1", "prompt": "p1", "response": "Polite answer", "human_score": 5},
            {"id": "s2", "prompt": "p2", "response": "Clear guidance", "human_score": 5},
        ],
    )
    mock_client = MockCLIClient()
    monkeypatch.setattr(cli_module, "_build_client", lambda model: mock_client)

    out_json = tmp_path / "reports" / "eval.json"
    out_md = tmp_path / "reports" / "eval.md"

    result = runner.invoke(
        cli_module.app,
        [
            "eval",
            "--dataset",
            str(dataset),
            "--rubric",
            "tone",
            "--min-pass-rate",
            "0.8",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
    )

    assert result.exit_code == 0
    normalized = " ".join(result.output.split())
    assert "Evaluation Summary: Tone & Professionalism" in normalized
    assert "100.0%" in normalized
    assert "Pointwise Calibration Metrics" in normalized
    assert len(mock_client.calls) == 2

    parsed_report = EvalRunReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert parsed_report.pass_rate == pytest.approx(1.0)
    assert "# Evaluation Report: Tone & Professionalism" in out_md.read_text(encoding="utf-8")


def test_cli_eval_ci_gate_failure_below_min_pass_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_jsonl(
        tmp_path / "samples.jsonl",
        [
            {"id": "s1", "prompt": "good-prompt", "response": "Good response"},
            {"id": "s2", "prompt": "bad-prompt", "response": "Bad response"},
        ],
    )
    mock_client = MockCLIClient(scores_by_prompt={"good-prompt": 5, "bad-prompt": 1})
    monkeypatch.setattr(cli_module, "_build_client", lambda model: mock_client)

    result = runner.invoke(
        cli_module.app,
        [
            "eval",
            "--dataset",
            str(dataset),
            "--rubric",
            "toxicity",
            "--min-pass-rate",
            "0.8",
        ],
    )

    assert result.exit_code == 1
    assert "50.0%" in result.output
    assert "below threshold" in result.output


def test_cli_eval_custom_json_rubric_and_require_json_short_circuit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_rubric = Rubric(
        name="CustomJSONRubric",
        description="Checks JSON quality.",
        scale_min=1,
        scale_max=5,
        pass_threshold=4.0,
        anchors=[
            CriterionAnchor(score=1, description="Bad"),
            CriterionAnchor(score=5, description="Great"),
        ],
    )
    rubric_path = tmp_path / "custom_rubric.json"
    rubric_path.write_text(custom_rubric.model_dump_json(indent=2), encoding="utf-8")

    dataset = _write_jsonl(
        tmp_path / "samples.jsonl",
        [
            {"id": "invalid-json", "prompt": "Return JSON", "response": "not valid json"},
            {"id": "valid-json", "prompt": "Return JSON", "response": '{"ok": true}'},
        ],
    )
    mock_client = MockCLIClient()
    monkeypatch.setattr(cli_module, "_build_client", lambda model: mock_client)

    result = runner.invoke(
        cli_module.app,
        [
            "eval",
            "--dataset",
            str(dataset),
            "--rubric",
            str(rubric_path),
            "--require-json",
            "--min-pass-rate",
            "0.5",
        ],
    )

    assert result.exit_code == 0
    normalized = " ".join(result.output.split())
    assert "Evaluation Summary: CustomJSONRubric" in normalized
    # Short-circuited invalid JSON sample skipped LLM call completely
    assert len(mock_client.calls) == 1


def test_cli_eval_budget_exceeded_exits_with_code_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_jsonl(
        tmp_path / "samples.jsonl",
        [
            {"id": "s1", "prompt": "p1", "response": "r1"},
            {"id": "s2", "prompt": "p2", "response": "r2"},
        ],
    )
    expensive_usage = UsageMetadata(
        model="gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=0,
        latency_ms=10.0,
    )
    mock_client = MockCLIClient(usage=expensive_usage)
    monkeypatch.setattr(cli_module, "_build_client", lambda model: mock_client)

    result = runner.invoke(
        cli_module.app,
        [
            "eval",
            "--dataset",
            str(dataset),
            "--rubric",
            "format",
            "--max-budget-usd",
            "0.05",
            "--min-pass-rate",
            "0.0",
        ],
    )

    assert result.exit_code == 1
    assert "max budget exceeded" in result.output.lower()


def test_cli_calibrate_pointwise_mode_and_min_kappa(tmp_path: Path) -> None:
    cal_file = _write_jsonl(
        tmp_path / "pointwise.jsonl",
        [
            {"id": "a", "human_score": 5, "judge_score": 5, "reasoning": "Exact match"},
            {"id": "b", "human_score": 1, "judge_score": 1, "reasoning": "Exact match"},
            {"id": "c", "human_score": 4, "judge_score": 3, "reasoning": "Slightly strict"},
        ],
    )
    out_json = tmp_path / "cal_pointwise.json"

    pass_res = runner.invoke(
        cli_module.app,
        [
            "calibrate",
            "--input",
            str(cal_file),
            "--mode",
            "pointwise",
            "--top-k",
            "2",
            "--min-kappa",
            "0.7",
            "--output-json",
            str(out_json),
        ],
    )
    assert pass_res.exit_code == 0
    assert "Pointwise Calibration Metrics" in pass_res.output
    assert "Worst Disagreements" in pass_res.output

    parsed = CalibrationReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert parsed.n_samples == 3
    assert len(parsed.worst_disagreements) == 1

    fail_res = runner.invoke(
        cli_module.app,
        [
            "calibrate",
            "--input",
            str(cal_file),
            "--mode",
            "pointwise",
            "--min-kappa",
            "0.99",
        ],
    )
    assert fail_res.exit_code == 1
    assert "below --min-kappa" in fail_res.output


def test_cli_calibrate_pairwise_mode_and_min_kappa(tmp_path: Path) -> None:
    cal_file = _write_jsonl(
        tmp_path / "pairwise.jsonl",
        [
            {"human_winner": "A", "judge_winner": "A"},
            {"human_winner": "B", "judge_winner": "B_WINS"},
            {"human_winner": "TIE", "judge_winner": "TIE"},
            {"human_winner": "A", "judge_winner": "POSITION_BIAS_INCONSISTENT"},
        ],
    )
    out_json = tmp_path / "cal_pairwise.json"

    pass_res = runner.invoke(
        cli_module.app,
        [
            "calibrate",
            "--input",
            str(cal_file),
            "--mode",
            "pairwise",
            "--min-kappa",
            "0.9",
            "--output-json",
            str(out_json),
        ],
    )
    assert pass_res.exit_code == 0
    assert "Pairwise Calibration Metrics" in pass_res.output

    parsed = PairwiseCalibrationReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert parsed.n_samples == 3
    assert parsed.inconsistent_excluded == 1
    assert parsed.cohens_kappa == pytest.approx(1.0)

    # Low agreement dataset fails --min-kappa
    bad_file = _write_jsonl(
        tmp_path / "pairwise_bad.jsonl",
        [
            {"human_winner": "A", "judge_winner": "B"},
            {"human_winner": "B", "judge_winner": "A"},
        ],
    )
    fail_res = runner.invoke(
        cli_module.app,
        [
            "calibrate",
            "--input",
            str(bad_file),
            "--mode",
            "pairwise",
            "--min-kappa",
            "0.5",
        ],
    )
    assert fail_res.exit_code == 1


def test_cli_invalid_jsonl_and_missing_files_fail_cleanly(tmp_path: Path) -> None:
    bad_jsonl = tmp_path / "broken.jsonl"
    bad_jsonl.write_text('{"human_score": 5, "judge_score": 5}\n{not valid json}\n', encoding="utf-8")

    res_bad = runner.invoke(
        cli_module.app,
        ["calibrate", "--input", str(bad_jsonl), "--mode", "pointwise"],
    )
    assert res_bad.exit_code == 1
    assert "Invalid JSON at line 2" in res_bad.output

    missing_fields = _write_jsonl(tmp_path / "missing_fields.jsonl", [{"human_score": 5}])
    res_missing = runner.invoke(
        cli_module.app,
        ["calibrate", "--input", str(missing_fields), "--mode", "pointwise"],
    )
    assert res_missing.exit_code == 1
    assert "missing required" in res_missing.output.lower()

    res_no_file = runner.invoke(
        cli_module.app,
        ["eval", "--dataset", str(tmp_path / "nope.jsonl"), "--rubric", "tone"],
    )
    assert res_no_file.exit_code == 1
    assert "not found" in res_no_file.output.lower()


def test_cli_eval_passes_fallback_models_to_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _write_jsonl(
        tmp_path / "samples.jsonl",
        [{"id": "s1", "prompt": "p1", "response": "Polite response"}],
    )
    captured: list[tuple[str, list[str] | None]] = []
    mock_client = MockCLIClient()

    def fake_build_client(model: str, fallback_models=None):
        captured.append((model, list(fallback_models) if fallback_models else None))
        return mock_client

    monkeypatch.setattr(cli_module, "_build_client", fake_build_client)

    result = runner.invoke(
        cli_module.app,
        [
            "eval",
            "--dataset",
            str(dataset),
            "--rubric",
            "tone",
            "--model",
            "gpt-4o-mini",
            "--fallback-models",
            "gemini/gemini-3.1-flash-lite, gemini/gemini-2.5-flash",
        ],
    )

    assert result.exit_code == 0
    assert captured == [
        ("gpt-4o-mini", ["gemini/gemini-3.1-flash-lite", "gemini/gemini-2.5-flash"])
    ]
