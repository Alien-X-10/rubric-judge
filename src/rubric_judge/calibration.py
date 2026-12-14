"""Human-judge alignment, kappa/correlation calibration metrics, and error mining."""

from collections.abc import Sequence
import math
from typing import Literal, TypeVar

import numpy as np
from pydantic import Field
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from rubric_judge.schemas import PairwiseOutcome, PairwiseVerdict, StrictBaseModel

LabelT = TypeVar("LabelT", int, str)

_PAIRWISE_OUTCOME_TO_LABEL: dict[PairwiseOutcome, Literal["A", "B", "TIE"]] = {
    PairwiseOutcome.A_WINS: "A",
    PairwiseOutcome.B_WINS: "B",
    PairwiseOutcome.TIE: "TIE",
}

_VALID_PAIRWISE_LABELS = frozenset({"A", "B", "TIE"})


class DisagreementCase(StrictBaseModel):
    """Single human-vs-judge disagreement extracted for error analysis."""

    sample_id: str | int
    human_score: int
    judge_score: int
    abs_error: int = Field(ge=0)
    judge_reasoning: str | None = None


class CalibrationReport(StrictBaseModel):
    """Calibration metrics and error mining summary for pointwise score alignment."""

    n_samples: int = Field(ge=1)
    raw_agreement: float = Field(ge=0.0, le=1.0)
    cohens_kappa: float
    quadratic_weighted_kappa: float
    spearman_rho: float
    mean_bias: float
    labels: list[int]
    confusion_matrix: list[list[int]]
    worst_disagreements: list[DisagreementCase]
    interpretation: str


class PairwiseCalibrationReport(StrictBaseModel):
    """Calibration metrics comparing human pairwise preferences against PairwiseJudge verdicts."""

    n_samples: int = Field(ge=1)
    raw_agreement: float = Field(ge=0.0, le=1.0)
    cohens_kappa: float
    labels: list[str]
    confusion_matrix: list[list[int]]
    inconsistent_excluded: int = Field(ge=0)
    interpretation: str


def _interpret_kappa(kappa: float) -> str:
    """Map a kappa score to the standard Landis & Koch (1977) agreement band."""
    if kappa < 0.0:
        return "poor"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"


def _sanitize_finite(value: float, fallback: float = 0.0) -> float:
    """Ensure metric floats are native finite Python floats rather than NaN/Inf."""
    scalar = float(value)
    return scalar if math.isfinite(scalar) else fallback


def _compute_kappa_and_matrix(
    y_true: Sequence[LabelT],
    y_pred: Sequence[LabelT],
    *,
    weights: str | None = None,
) -> tuple[float, list[LabelT], list[list[int]]]:
    """Compute finite kappa and confusion matrix without single-label runtime warnings."""
    labels = sorted(set(y_true) | set(y_pred))
    if len(labels) == 1:
        return 1.0, labels, [[len(y_true)]]

    kappa = cohen_kappa_score(
        y_true,
        y_pred,
        labels=labels,
        weights=weights,
        replace_undefined_by=0.0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return _sanitize_finite(kappa, 0.0), labels, matrix


def _coerce_score_list(values: Sequence[int], name: str) -> list[int]:
    """Validate and convert integer rubric scores to native Python ints."""
    result: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain integer scores, got {type(item).__name__}.")
        result.append(int(item))
    return result


def evaluate_judge_calibration(
    human_scores: Sequence[int],
    judge_scores: Sequence[int],
    sample_ids: Sequence[str | int] | None = None,
    reasonings: Sequence[str | None] | None = None,
    top_k_errors: int = 5,
) -> CalibrationReport:
    """Compute pointwise alignment metrics and mine the largest human-judge disagreements."""
    if not human_scores:
        raise ValueError("human_scores and judge_scores must be non-empty.")
    if len(human_scores) != len(judge_scores):
        raise ValueError(
            f"Length mismatch: human_scores ({len(human_scores)}) != judge_scores ({len(judge_scores)})."
        )
    if sample_ids is not None and len(sample_ids) != len(human_scores):
        raise ValueError(
            f"Length mismatch: sample_ids ({len(sample_ids)}) != human_scores ({len(human_scores)})."
        )
    if reasonings is not None and len(reasonings) != len(human_scores):
        raise ValueError(
            f"Length mismatch: reasonings ({len(reasonings)}) != human_scores ({len(human_scores)})."
        )
    if top_k_errors < 0:
        raise ValueError("top_k_errors must be >= 0.")

    humans = _coerce_score_list(human_scores, "human_scores")
    judges = _coerce_score_list(judge_scores, "judge_scores")
    n_samples = len(humans)

    raw_agreement = sum(h == j for h, j in zip(humans, judges)) / n_samples
    mean_bias = float(np.mean(np.asarray(judges, dtype=float) - np.asarray(humans, dtype=float)))

    cohens_kappa, labels, matrix = _compute_kappa_and_matrix(humans, judges)
    qwk, _, _ = _compute_kappa_and_matrix(humans, judges, weights="quadratic")

    if len(set(humans)) < 2 or len(set(judges)) < 2:
        spearman_rho = 0.0
    else:
        spearman_rho = _sanitize_finite(spearmanr(humans, judges).statistic, 0.0)

    disagreements: list[DisagreementCase] = []
    for idx, (h_score, j_score) in enumerate(zip(humans, judges)):
        abs_error = abs(j_score - h_score)
        if abs_error > 0:
            sample_id: str | int = sample_ids[idx] if sample_ids is not None else idx
            reasoning = reasonings[idx] if reasonings is not None else None
            disagreements.append(
                DisagreementCase(
                    sample_id=sample_id,
                    human_score=h_score,
                    judge_score=j_score,
                    abs_error=abs_error,
                    judge_reasoning=reasoning,
                )
            )

    disagreements.sort(key=lambda case: case.abs_error, reverse=True)
    worst_disagreements = disagreements[:top_k_errors] if top_k_errors > 0 else []

    return CalibrationReport(
        n_samples=n_samples,
        raw_agreement=raw_agreement,
        cohens_kappa=cohens_kappa,
        quadratic_weighted_kappa=qwk,
        spearman_rho=spearman_rho,
        mean_bias=mean_bias,
        labels=labels,
        confusion_matrix=matrix,
        worst_disagreements=worst_disagreements,
        interpretation=_interpret_kappa(qwk),
    )


def evaluate_pairwise_calibration(
    human_winners: Sequence[Literal["A", "B", "TIE"]],
    judge_verdicts: Sequence[PairwiseVerdict | Literal["A", "B", "TIE"]],
    exclude_inconsistent: bool = True,
) -> PairwiseCalibrationReport:
    """Compute agreement and Cohen's kappa between human preferences and pairwise judge verdicts."""
    if not human_winners:
        raise ValueError("human_winners and judge_verdicts must be non-empty.")
    if len(human_winners) != len(judge_verdicts):
        raise ValueError(
            f"Length mismatch: human_winners ({len(human_winners)}) != judge_verdicts ({len(judge_verdicts)})."
        )

    filtered_humans: list[str] = []
    filtered_judges: list[str] = []
    inconsistent_excluded = 0

    for human_label, judge_item in zip(human_winners, judge_verdicts):
        if human_label not in _VALID_PAIRWISE_LABELS:
            raise ValueError(
                f"Invalid human_winner '{human_label}'. Expected one of 'A', 'B', or 'TIE'."
            )

        if isinstance(judge_item, PairwiseVerdict):
            if judge_item.outcome is PairwiseOutcome.POSITION_BIAS_INCONSISTENT:
                if exclude_inconsistent:
                    inconsistent_excluded += 1
                    continue
                judge_label = PairwiseOutcome.POSITION_BIAS_INCONSISTENT.value
            else:
                judge_label = _PAIRWISE_OUTCOME_TO_LABEL[judge_item.outcome]
        elif isinstance(judge_item, str) and judge_item in _VALID_PAIRWISE_LABELS:
            judge_label = judge_item
        else:
            raise ValueError(
                f"Invalid judge verdict {judge_item!r}. Expected PairwiseVerdict or 'A'/'B'/'TIE'."
            )

        filtered_humans.append(human_label)
        filtered_judges.append(judge_label)

    if not filtered_humans:
        raise ValueError(
            "No valid samples remain after excluding position-bias-inconsistent verdicts."
        )

    n_samples = len(filtered_humans)
    raw_agreement = sum(h == j for h, j in zip(filtered_humans, filtered_judges)) / n_samples
    cohens_kappa, labels, matrix = _compute_kappa_and_matrix(filtered_humans, filtered_judges)

    return PairwiseCalibrationReport(
        n_samples=n_samples,
        raw_agreement=raw_agreement,
        cohens_kappa=cohens_kappa,
        labels=labels,
        confusion_matrix=matrix,
        inconsistent_excluded=inconsistent_excluded,
        interpretation=_interpret_kappa(cohens_kappa),
    )
