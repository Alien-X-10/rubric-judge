"""Unit tests for pointwise and pairwise human-judge calibration metrics."""

import json
import math
import warnings

import pytest

from rubric_judge import (
    CalibrationReport,
    DisagreementCase,
    PairwiseCalibrationReport,
    evaluate_judge_calibration,
    evaluate_pairwise_calibration,
)
from rubric_judge.schemas import PairwiseOutcome, PairwiseRawChoice, PairwiseVerdict


def _make_pairwise_verdict(outcome: PairwiseOutcome) -> PairwiseVerdict:
    raw_map = {
        PairwiseOutcome.A_WINS: ("A", "B"),
        PairwiseOutcome.B_WINS: ("B", "A"),
        PairwiseOutcome.TIE: ("TIE", "TIE"),
        PairwiseOutcome.POSITION_BIAS_INCONSISTENT: ("A", "A"),
    }
    fwd_w, rev_w = raw_map[outcome]
    return PairwiseVerdict(
        outcome=outcome,
        forward_choice=PairwiseRawChoice(step_by_step_reasoning="Fwd", winner=fwd_w),  # type: ignore[arg-type]
        reverse_choice=PairwiseRawChoice(step_by_step_reasoning="Rev", winner=rev_w),  # type: ignore[arg-type]
        position_consistent=outcome is not PairwiseOutcome.POSITION_BIAS_INCONSISTENT,
        reasoning_forward="Fwd",
        reasoning_reverse="Rev",
    )


def test_pointwise_calibration_perfect_agreement() -> None:
    scores = [1, 2, 3, 4, 5]
    report = evaluate_judge_calibration(scores, scores)

    assert isinstance(report, CalibrationReport)
    assert report.n_samples == 5
    assert report.raw_agreement == pytest.approx(1.0)
    assert report.cohens_kappa == pytest.approx(1.0)
    assert report.quadratic_weighted_kappa == pytest.approx(1.0)
    assert report.spearman_rho == pytest.approx(1.0)
    assert report.mean_bias == pytest.approx(0.0)
    assert report.labels == [1, 2, 3, 4, 5]
    assert report.confusion_matrix == [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ]
    assert report.worst_disagreements == []
    assert report.interpretation == "almost perfect"


def test_pointwise_calibration_leniency_and_strictness_bias() -> None:
    human = [1, 2, 3, 4, 2, 3]
    lenient_judge = [s + 1 for s in human]
    strict_human = [s + 1 for s in human]
    strict_judge = human

    lenient_report = evaluate_judge_calibration(human, lenient_judge)
    assert lenient_report.mean_bias == pytest.approx(1.0)

    strict_report = evaluate_judge_calibration(strict_human, strict_judge)
    assert strict_report.mean_bias == pytest.approx(-1.0)


def test_pointwise_calibration_skewed_distribution_kappa_paradox() -> None:
    human = [5] * 9 + [1]
    judge = [5] * 10

    report = evaluate_judge_calibration(human, judge)
    assert report.raw_agreement == pytest.approx(0.9)
    assert report.cohens_kappa == pytest.approx(0.0)
    assert report.quadratic_weighted_kappa == pytest.approx(0.0)


def test_qwk_penalizes_large_gaps_more_than_adjacent_gaps() -> None:
    human = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    adjacent_error_judge = [1, 2, 3, 5, 5, 1, 2, 3, 4, 5]  # single gap: 4 vs 5 (diff=1)
    extreme_error_judge = [5, 2, 3, 4, 5, 1, 2, 3, 4, 5]  # single gap: 1 vs 5 (diff=4)

    adjacent_report = evaluate_judge_calibration(human, adjacent_error_judge)
    extreme_report = evaluate_judge_calibration(human, extreme_error_judge)

    assert adjacent_report.raw_agreement == pytest.approx(extreme_report.raw_agreement)
    assert adjacent_report.cohens_kappa == pytest.approx(extreme_report.cohens_kappa)
    assert adjacent_report.quadratic_weighted_kappa > extreme_report.quadratic_weighted_kappa


@pytest.mark.parametrize(
    ("human", "judge", "expected_kappa", "expected_qwk", "expected_interp"),
    [
        ([5, 5, 5], [5, 5, 5], 1.0, 1.0, "almost perfect"),
        ([5, 5, 5], [4, 4, 4], 0.0, 0.0, "slight"),
        ([5, 5, 5], [4, 5, 5], 0.0, 0.0, "slight"),
        ([4], [4], 1.0, 1.0, "almost perfect"),
    ],
)
def test_constant_and_single_sample_inputs_produce_finite_json_and_no_warnings(
    human: list[int],
    judge: list[int],
    expected_kappa: float,
    expected_qwk: float,
    expected_interp: str,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = evaluate_judge_calibration(human, judge)

    assert caught == []
    assert math.isfinite(report.cohens_kappa)
    assert math.isfinite(report.quadratic_weighted_kappa)
    assert math.isfinite(report.spearman_rho)
    assert report.cohens_kappa == pytest.approx(expected_kappa)
    assert report.quadratic_weighted_kappa == pytest.approx(expected_qwk)
    assert report.spearman_rho == pytest.approx(0.0)
    assert report.interpretation == expected_interp

    serialized = report.model_dump_json()
    parsed = json.loads(serialized)
    assert parsed["n_samples"] == len(human)


def test_worst_disagreements_sorting_and_top_k_cutoff() -> None:
    human = [5, 1, 3, 2, 4]
    judge = [5, 5, 1, 3, 1]  # errors: 0, 4, 2, 1, 3
    ids = ["s0", "s1", "s2", "s3", "s4"]
    reasonings = ["r0", "r1", "r2", "r3", "r4"]

    report = evaluate_judge_calibration(
        human,
        judge,
        sample_ids=ids,
        reasonings=reasonings,
        top_k_errors=2,
    )

    assert len(report.worst_disagreements) == 2
    assert report.worst_disagreements[0] == DisagreementCase(
        sample_id="s1",
        human_score=1,
        judge_score=5,
        abs_error=4,
        judge_reasoning="r1",
    )
    assert report.worst_disagreements[1] == DisagreementCase(
        sample_id="s4",
        human_score=4,
        judge_score=1,
        abs_error=3,
        judge_reasoning="r4",
    )

    zero_k = evaluate_judge_calibration(human, judge, top_k_errors=0)
    assert zero_k.worst_disagreements == []


def test_pointwise_calibration_input_validation_errors() -> None:
    with pytest.raises(ValueError):
        evaluate_judge_calibration([], [])
    with pytest.raises(ValueError):
        evaluate_judge_calibration([1, 2], [1])
    with pytest.raises(ValueError):
        evaluate_judge_calibration([1, 2], [1, 2], sample_ids=["only-one"])
    with pytest.raises(ValueError):
        evaluate_judge_calibration([1, 2], [1, 2], reasonings=["only-one"])
    with pytest.raises(ValueError):
        evaluate_judge_calibration([1, 2], [1, 2], top_k_errors=-1)
    with pytest.raises(ValueError):
        evaluate_judge_calibration([True, False], [1, 0])  # type: ignore[list-item]


def test_pairwise_calibration_with_excluded_and_included_inconsistent_verdicts() -> None:
    human_winners = ["A", "B", "TIE", "A", "B"]
    judge_verdicts = [
        _make_pairwise_verdict(PairwiseOutcome.A_WINS),
        _make_pairwise_verdict(PairwiseOutcome.B_WINS),
        _make_pairwise_verdict(PairwiseOutcome.TIE),
        _make_pairwise_verdict(PairwiseOutcome.POSITION_BIAS_INCONSISTENT),
        "B",
    ]

    report = evaluate_pairwise_calibration(human_winners, judge_verdicts)  # type: ignore[arg-type]
    assert isinstance(report, PairwiseCalibrationReport)
    assert report.n_samples == 4
    assert report.inconsistent_excluded == 1
    assert report.raw_agreement == pytest.approx(1.0)
    assert report.cohens_kappa == pytest.approx(1.0)
    assert report.labels == ["A", "B", "TIE"]
    assert report.interpretation == "almost perfect"

    included_report = evaluate_pairwise_calibration(
        human_winners, judge_verdicts, exclude_inconsistent=False  # type: ignore[arg-type]
    )
    assert included_report.n_samples == 5
    assert included_report.inconsistent_excluded == 0
    assert included_report.raw_agreement == pytest.approx(0.8)
    assert "POSITION_BIAS_INCONSISTENT" in included_report.labels


def test_pairwise_calibration_validation_and_all_inconsistent_error() -> None:
    with pytest.raises(ValueError):
        evaluate_pairwise_calibration([], [])
    with pytest.raises(ValueError):
        evaluate_pairwise_calibration(["A"], ["A", "B"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        evaluate_pairwise_calibration(["INVALID"], ["A"])  # type: ignore[list-item]

    all_inconsistent = [
        _make_pairwise_verdict(PairwiseOutcome.POSITION_BIAS_INCONSISTENT),
        _make_pairwise_verdict(PairwiseOutcome.POSITION_BIAS_INCONSISTENT),
    ]
    with pytest.raises(ValueError, match="No valid samples remain"):
        evaluate_pairwise_calibration(["A", "B"], all_inconsistent)
