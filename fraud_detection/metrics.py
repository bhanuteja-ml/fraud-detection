"""Evaluation metrics and operating-point selection.

Fraud evaluation is mostly threshold discipline. Ranking metrics say whether
the model puts fraud near the top; the operating point says what the business
actually experiences: how much fraud is caught, how many good customers are
interrupted, and how many alerts analysts must review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class ConfusionCounts:
    """Confusion-matrix counts at one threshold."""

    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


@dataclass(frozen=True)
class ThresholdMetrics:
    """Metrics produced by applying one probability threshold."""

    threshold: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    false_positive_rate: float
    accuracy: float
    balanced_accuracy: float
    alert_rate: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _validate_binary_inputs(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.shape != y_score.shape:
        raise ValueError("y_true and y_score must have the same shape")
    if y_true.size == 0:
        raise ValueError("y_true and y_score must not be empty")
    if not np.isfinite(y_score).all():
        raise ValueError("y_score must contain only finite values")
    return y_true.astype(int), y_score


def confusion_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> ConfusionCounts:
    """Return confusion counts for predictions ``score >= threshold``."""

    y_true, y_score = _validate_binary_inputs(y_true, y_score)
    predicted_positive = y_score >= threshold
    actual_positive = y_true == 1

    return ConfusionCounts(
        true_positive=int(np.sum(predicted_positive & actual_positive)),
        false_positive=int(np.sum(predicted_positive & ~actual_positive)),
        true_negative=int(np.sum(~predicted_positive & ~actual_positive)),
        false_negative=int(np.sum(~predicted_positive & actual_positive)),
    )


def metrics_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> ThresholdMetrics:
    """Compute thresholded classification metrics."""

    counts = confusion_at_threshold(y_true, y_score, threshold)
    tp, fp, tn, fn = (
        counts.true_positive,
        counts.false_positive,
        counts.true_negative,
        counts.false_negative,
    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / (tp + fp + tn + fn)
    specificity = tn / (tn + fp) if tn + fp else 0.0
    alert_rate = (tp + fp) / (tp + fp + tn + fn)

    return ThresholdMetrics(
        threshold=float(threshold),
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        precision=float(precision),
        recall=float(recall),
        false_positive_rate=float(false_positive_rate),
        accuracy=float(accuracy),
        balanced_accuracy=float((recall + specificity) / 2.0),
        alert_rate=float(alert_rate),
    )


def threshold_sweep(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    candidate_thresholds: np.ndarray | None = None,
) -> list[ThresholdMetrics]:
    """Evaluate many thresholds efficiently using sorted cumulative counts."""

    y_true, y_score = _validate_binary_inputs(y_true, y_score)
    if candidate_thresholds is None:
        # A dense quantile grid is enough to locate the operating region and
        # keeps the sweep reproducible without depending on every unique score.
        candidate_thresholds = np.unique(np.quantile(y_score, np.linspace(0.0, 1.0, 2001)))

    order = np.argsort(-y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_labels = y_true[order]
    cumulative_tp = np.cumsum(sorted_labels == 1)
    cumulative_fp = np.cumsum(sorted_labels == 0)
    total_positive = int(np.sum(y_true == 1))
    total_negative = int(np.sum(y_true == 0))
    total = len(y_true)

    sweep: list[ThresholdMetrics] = []
    for threshold in candidate_thresholds:
        # Scores are sorted descending; searchsorted on the negated array gives
        # the count predicted positive at score >= threshold.
        predicted_positive = int(np.searchsorted(-sorted_scores, -float(threshold), side="right"))
        tp = int(cumulative_tp[predicted_positive - 1]) if predicted_positive else 0
        fp = int(cumulative_fp[predicted_positive - 1]) if predicted_positive else 0
        fn = total_positive - tp
        tn = total_negative - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / total_positive if total_positive else 0.0
        false_positive_rate = fp / total_negative if total_negative else 0.0
        specificity = tn / total_negative if total_negative else 0.0
        sweep.append(
            ThresholdMetrics(
                threshold=float(threshold),
                true_positive=tp,
                false_positive=fp,
                true_negative=tn,
                false_negative=fn,
                precision=float(precision),
                recall=float(recall),
                false_positive_rate=float(false_positive_rate),
                accuracy=float((tp + tn) / total),
                balanced_accuracy=float((recall + specificity) / 2.0),
                alert_rate=float((tp + fp) / total),
            )
        )
    return sweep


def select_operating_point(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    max_false_positive_rate: float = 0.02,
) -> ThresholdMetrics:
    """Select the validation threshold maximizing recall under an FPR budget.

    The threshold is chosen on validation data only. Test data is reserved for
    reporting, because tuning a threshold on the test set would turn the final
    metrics into another round of training.
    """

    if not 0.0 <= max_false_positive_rate <= 1.0:
        raise ValueError("max_false_positive_rate must be between 0 and 1")

    eligible = [
        metrics
        for metrics in threshold_sweep(y_true, y_score)
        if metrics.false_positive_rate <= max_false_positive_rate
    ]
    if not eligible:
        raise ValueError("no threshold satisfies the false-positive-rate budget")

    # Maximize recall; break ties toward higher precision, then lower FPR.
    return max(
        eligible,
        key=lambda metrics: (
            metrics.recall,
            metrics.precision,
            -metrics.false_positive_rate,
            metrics.threshold,
        ),
    )


def ranking_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Return threshold-free ranking and probability-quality metrics."""

    y_true, y_score = _validate_binary_inputs(y_true, y_score)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc_average_precision": float(average_precision_score(y_true, y_score)),
        "brier_score": float(brier_score_loss(y_true, y_score)),
    }


def calibration_bins(
    y_true: np.ndarray, y_score: np.ndarray, *, n_bins: int = 10
) -> list[dict[str, float | int]]:
    """Build quantile calibration bins.

    Quantile bins put similar numbers of transactions in each bin. With a 1%
    fraud rate, equal-width bins near 1.0 would contain almost no observations
    and would make the reliability curve look more precise than it is.
    """

    y_true, y_score = _validate_binary_inputs(y_true, y_score)
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")

    edges = np.unique(np.quantile(y_score, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        edges = np.array([0.0, 0.5, 1.0])
    bin_index = np.clip(np.digitize(y_score, edges[1:-1], right=False), 0, len(edges) - 2)

    bins: list[dict[str, float | int]] = []
    for index in range(len(edges) - 1):
        mask = bin_index == index
        if not np.any(mask):
            continue
        bins.append(
            {
                "bin": int(index + 1),
                "lower_edge": float(edges[index]),
                "upper_edge": float(edges[index + 1]),
                "count": int(np.sum(mask)),
                "mean_predicted_probability": float(np.mean(y_score[mask])),
                "observed_fraud_rate": float(np.mean(y_true[mask])),
            }
        )
    return bins


def business_translation(
    *,
    base_rate: float,
    recall: float,
    false_positive_rate: float,
    transactions_per_day: int = 1_000_000,
) -> dict[str, float]:
    """Translate threshold metrics into operational volumes.

    The default volume is an explicit scaling assumption (1M transactions/day),
    not a claim about the synthetic dataset's own daily count.
    """

    if not 0.0 <= base_rate <= 1.0:
        raise ValueError("base_rate must be between 0 and 1")
    if not 0.0 <= recall <= 1.0:
        raise ValueError("recall must be between 0 and 1")
    if not 0.0 <= false_positive_rate <= 1.0:
        raise ValueError("false_positive_rate must be between 0 and 1")
    if transactions_per_day <= 0:
        raise ValueError("transactions_per_day must be positive")

    fraud_transactions = base_rate * transactions_per_day
    legitimate_transactions = (1.0 - base_rate) * transactions_per_day
    fraud_caught = recall * fraud_transactions
    fraud_missed = fraud_transactions - fraud_caught
    false_alerts = false_positive_rate * legitimate_transactions
    total_alerts = fraud_caught + false_alerts

    return {
        "transactions_per_day_assumption": float(transactions_per_day),
        "expected_fraud_per_day": float(fraud_transactions),
        "fraud_caught_per_day": float(fraud_caught),
        "fraud_missed_per_day": float(fraud_missed),
        "false_alerts_per_day": float(false_alerts),
        "total_alerts_per_day": float(total_alerts),
        "alert_precision": float(fraud_caught / total_alerts) if total_alerts else 0.0,
    }
