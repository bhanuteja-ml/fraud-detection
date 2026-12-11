import numpy as np
import pytest

from fraud_detection.metrics import (
    business_translation,
    calibration_bins,
    confusion_at_threshold,
    metrics_at_threshold,
    ranking_metrics,
    select_operating_point,
)


def test_confusion_and_metrics_on_toy_arrays() -> None:
    y_true = np.array([1, 1, 0, 0, 0])
    y_score = np.array([0.9, 0.4, 0.8, 0.2, 0.1])

    counts = confusion_at_threshold(y_true, y_score, 0.5)
    metrics = metrics_at_threshold(y_true, y_score, 0.5)

    assert counts.true_positive == 1
    assert counts.false_positive == 1
    assert counts.true_negative == 2
    assert counts.false_negative == 1
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.false_positive_rate == pytest.approx(1 / 3)
    assert metrics.accuracy == pytest.approx(0.6)


def test_ranking_metrics_for_perfect_ranking() -> None:
    metrics = ranking_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc_average_precision"] == pytest.approx(1.0)
    assert 0.0 <= metrics["brier_score"] <= 1.0


def test_select_operating_point_respects_fpr_budget_and_maximizes_recall() -> None:
    y_true = np.array([1, 1, 1, 1] + [0] * 96)
    # One legitimate transaction scores 0.95, above the weakest fraud score
    # (0.94). Catching every fraud therefore costs exactly one false positive,
    # which a 2% FPR budget allows (1/96 ≈ 1.04%).
    y_score = np.array([0.99, 0.98, 0.97, 0.94, 0.95] + [0.10] * 95)

    operating_point = select_operating_point(y_true, y_score, max_false_positive_rate=0.02)

    assert operating_point.false_positive_rate <= 0.02
    assert operating_point.recall == pytest.approx(1.0)
    assert operating_point.false_positive == 1


def test_calibration_bins_cover_all_rows() -> None:
    y_true = np.array([0, 1] * 50)
    y_score = np.linspace(0.01, 0.99, 100)

    bins = calibration_bins(y_true, y_score, n_bins=10)

    assert sum(item["count"] for item in bins) == 100
    assert all(0.0 <= item["observed_fraud_rate"] <= 1.0 for item in bins)


def test_business_translation_math() -> None:
    translated = business_translation(
        base_rate=0.01,
        recall=0.85,
        false_positive_rate=0.02,
        transactions_per_day=1_000_000,
    )

    assert translated["expected_fraud_per_day"] == pytest.approx(10_000)
    assert translated["fraud_caught_per_day"] == pytest.approx(8_500)
    assert translated["fraud_missed_per_day"] == pytest.approx(1_500)
    assert translated["false_alerts_per_day"] == pytest.approx(19_800)
    assert translated["total_alerts_per_day"] == pytest.approx(28_300)
