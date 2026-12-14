"""Rubric-based LLM evaluation, calibration, and telemetry toolkit."""

from rubric_judge.calibration import (
    CalibrationReport,
    DisagreementCase,
    PairwiseCalibrationReport,
    evaluate_judge_calibration,
    evaluate_pairwise_calibration,
)
from rubric_judge.runner import EvalRunner, EvalRunReport, SampleEvalResult

__all__ = [
    "main",
    "CalibrationReport",
    "DisagreementCase",
    "PairwiseCalibrationReport",
    "evaluate_judge_calibration",
    "evaluate_pairwise_calibration",
    "EvalRunner",
    "EvalRunReport",
    "SampleEvalResult",
]


def main() -> None:
    print("Hello from rubric-judge!")
