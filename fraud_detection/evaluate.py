"""Train, evaluate, and report fraud models with locked operating points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_detection.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_transactions, split_by_time
from fraud_detection.metrics import (
    business_translation,
    calibration_bins,
    metrics_at_threshold,
    ranking_metrics,
    select_operating_point,
    threshold_sweep,
)
from fraud_detection.train import build_models


def _jsonable(value: Any) -> Any:
    """Convert numpy/pandas scalar values into JSON-safe Python values."""

    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _split_summary(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(len(frame)),
        "fraud_count": int(frame[TARGET_COLUMN].sum()),
        "fraud_rate": float(frame[TARGET_COLUMN].mean()),
        "start": str(frame["timestamp"].min()),
        "end": str(frame["timestamp"].max()),
    }


def _plot_curves(
    *,
    output_dir: Path,
    test_labels: np.ndarray,
    test_scores: dict[str, np.ndarray],
    champion_name: str,
    champion_validation_labels: np.ndarray,
    champion_validation_scores: np.ndarray,
    champion_threshold: float,
    fpr_budget: float,
    calibration: dict[str, list[dict[str, float | int]]],
) -> None:
    """Write PR, ROC, calibration, and threshold-sweep plots."""

    labels = {
        "logistic_regression": "Logistic regression",
        "hist_gradient_boosting": "HistGradientBoosting",
    }

    plt.figure(figsize=(7, 5))
    for model_name, scores in test_scores.items():
        precision, recall, _ = precision_recall_curve(test_labels, scores)
        plt.plot(recall, precision, linewidth=2, label=labels.get(model_name, model_name))
    plt.axhline(float(np.mean(test_labels)), color="gray", linestyle="--", linewidth=1, label="Base rate")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curve (test)")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    for model_name, scores in test_scores.items():
        fpr, tpr, _ = roc_curve(test_labels, scores)
        plt.plot(fpr, tpr, linewidth=2, label=labels.get(model_name, model_name))
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate (recall)")
    plt.title("ROC curve (test)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    calibration_axis_max = 0.0
    for model_name, bins in calibration.items():
        predicted = [float(item["mean_predicted_probability"]) for item in bins]
        observed = [float(item["observed_fraud_rate"]) for item in bins]
        calibration_axis_max = max(calibration_axis_max, max(predicted), max(observed))
        plt.plot(predicted, observed, marker="o", linewidth=2, label=labels.get(model_name, model_name))
    # Quantile-bin means live far below 1.0 at a 1% base rate. Scaling both
    # axes to the observed bin range keeps the reliability comparison readable
    # instead of compressing every point into the lower-left corner.
    calibration_axis_max = max(calibration_axis_max * 1.15, 0.01)
    plt.plot(
        [0, calibration_axis_max],
        [0, calibration_axis_max],
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Perfect calibration",
    )
    plt.xlim(0, calibration_axis_max)
    plt.ylim(0, calibration_axis_max)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraud rate")
    plt.title("Calibration by predicted-probability quantile (test)")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "calibration_curve.png", dpi=160)
    plt.close()

    sweep = threshold_sweep(champion_validation_labels, champion_validation_scores)
    thresholds = np.array([item.threshold for item in sweep])
    recalls = np.array([item.recall for item in sweep])
    precisions = np.array([item.precision for item in sweep])
    fprs = np.array([item.false_positive_rate for item in sweep])

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, recalls, linewidth=2, label="Recall")
    plt.plot(thresholds, precisions, linewidth=2, label="Precision")
    plt.plot(thresholds, fprs, linewidth=2, label="False-positive rate")
    plt.axhline(fpr_budget, color="gray", linestyle="--", linewidth=1, label="FPR budget")
    plt.axvline(
        champion_threshold,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=f"Locked threshold ({champion_threshold:.3f})",
    )
    plt.xlabel("Probability threshold")
    plt.ylabel("Rate")
    plt.title(f"Validation threshold sweep — {labels.get(champion_name, champion_name)}")
    # Focus the x-axis on the operating region around the locked threshold;
    # the full 0–1 range compresses the decision-relevant part of the sweep.
    plt.xlim(0, max(0.35, champion_threshold * 3))
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_dir / "threshold_sweep.png", dpi=160)
    plt.close()


def run_evaluation(
    *,
    output_dir: str | Path = "results",
    n_transactions: int = 200_000,
    seed: int = 42,
    max_false_positive_rate: float = 0.02,
    transactions_per_day: int = 1_000_000,
) -> dict[str, Any]:
    """Run the full experiment and write ``metrics.json`` plus plots."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    transactions = generate_transactions(n_transactions, seed=seed)
    split = split_by_time(transactions)

    x_train = split.train[FEATURE_COLUMNS]
    y_train = split.train[TARGET_COLUMN].to_numpy()
    x_validation = split.validation[FEATURE_COLUMNS]
    y_validation = split.validation[TARGET_COLUMN].to_numpy()
    x_test = split.test[FEATURE_COLUMNS]
    y_test = split.test[TARGET_COLUMN].to_numpy()

    models = build_models(seed=seed)
    model_results: dict[str, Any] = {}
    validation_scores: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}
    calibration: dict[str, list[dict[str, float | int]]] = {}

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        test_probabilities = model.predict_proba(x_test)[:, 1]
        validation_scores[model_name] = validation_probabilities
        test_scores[model_name] = test_probabilities

        validation_ranking = ranking_metrics(y_validation, validation_probabilities)
        test_ranking = ranking_metrics(y_test, test_probabilities)
        validation_operating_point = select_operating_point(
            y_validation,
            validation_probabilities,
            max_false_positive_rate=max_false_positive_rate,
        )
        locked_threshold = validation_operating_point.threshold
        test_at_locked_threshold = metrics_at_threshold(y_test, test_probabilities, locked_threshold)
        test_calibration = calibration_bins(y_test, test_probabilities)
        calibration[model_name] = test_calibration

        model_results[model_name] = {
            "validation_ranking": validation_ranking,
            "test_ranking": test_ranking,
            "validation_operating_point": validation_operating_point.to_dict(),
            "locked_threshold": locked_threshold,
            "test_at_locked_threshold": test_at_locked_threshold.to_dict(),
            "test_calibration_bins": test_calibration,
        }

    # Champion selection uses validation PR-AUC only. Test metrics are reported
    # after the choice, never used to make it.
    champion_name = max(
        model_results,
        key=lambda name: model_results[name]["validation_ranking"]["pr_auc_average_precision"],
    )
    champion = models[champion_name]
    champion_test = model_results[champion_name]["test_at_locked_threshold"]
    champion_threshold = float(model_results[champion_name]["locked_threshold"])

    importance = permutation_importance(
        champion,
        x_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )
    feature_importance = sorted(
        (
            {
                "feature": feature,
                "importance_mean": float(mean),
                "importance_std": float(std),
            }
            for feature, mean, std in zip(
                FEATURE_COLUMNS, importance.importances_mean, importance.importances_std, strict=True
            )
        ),
        key=lambda item: item["importance_mean"],
        reverse=True,
    )

    test_base_rate = float(np.mean(y_test))
    business = business_translation(
        base_rate=test_base_rate,
        recall=float(champion_test["recall"]),
        false_positive_rate=float(champion_test["false_positive_rate"]),
        transactions_per_day=transactions_per_day,
    )

    results: dict[str, Any] = {
        "experiment": {
            "seed": seed,
            "n_transactions": n_transactions,
            "target_fraud_rate": 0.01,
            "split": "chronological 60% train / 20% validation / 20% test",
            "fpr_budget_for_threshold_selection": max_false_positive_rate,
            "champion_selection_rule": "highest validation PR-AUC (average precision)",
        },
        "dataset": {
            "rows": int(len(transactions)),
            "fraud_count": int(transactions[TARGET_COLUMN].sum()),
            "fraud_rate": float(transactions[TARGET_COLUMN].mean()),
            "train": _split_summary(split.train),
            "validation": _split_summary(split.validation),
            "test": _split_summary(split.test),
        },
        "models": model_results,
        "champion": {
            "model": champion_name,
            "locked_threshold": champion_threshold,
            "test_at_locked_threshold": champion_test,
            "business_translation_at_test_base_rate": business,
            "accuracy_contrast": {
                "all_legitimate_baseline_accuracy": float(1.0 - test_base_rate),
                "champion_accuracy_at_locked_threshold": float(champion_test["accuracy"]),
                "note": (
                    "At a ~1% fraud rate, predicting every transaction as legitimate is "
                    "already ~99% accurate while catching no fraud. Accuracy therefore "
                    "cannot distinguish a useful fraud model from a useless one."
                ),
            },
            "permutation_importance_test": feature_importance,
        },
    }

    _plot_curves(
        output_dir=output_path,
        test_labels=y_test,
        test_scores=test_scores,
        champion_name=champion_name,
        champion_validation_labels=y_validation,
        champion_validation_scores=validation_scores[champion_name],
        champion_threshold=champion_threshold,
        fpr_budget=max_false_positive_rate,
        calibration=calibration,
    )

    metrics_path = output_path / "metrics.json"
    metrics_path.write_text(json.dumps(_jsonable(results), indent=2) + "\n", encoding="utf-8")
    return results


def _print_summary(results: dict[str, Any]) -> None:
    print("Fraud detection evaluation")
    print("==========================")
    dataset = results["dataset"]
    print(
        f"Dataset: {dataset['rows']:,} transactions, "
        f"{dataset['fraud_count']:,} fraud ({dataset['fraud_rate']:.2%})"
    )
    for model_name, model in results["models"].items():
        test = model["test_at_locked_threshold"]
        ranking = model["test_ranking"]
        print(
            f"{model_name}: ROC-AUC={ranking['roc_auc']:.4f}, "
            f"PR-AUC={ranking['pr_auc_average_precision']:.4f}, "
            f"threshold={model['locked_threshold']:.4f}, "
            f"test recall={test['recall']:.2%}, precision={test['precision']:.2%}, "
            f"FPR={test['false_positive_rate']:.2%}"
        )
    champion = results["champion"]
    business = champion["business_translation_at_test_base_rate"]
    print(f"Champion: {champion['model']}")
    print(
        "At 1M transactions/day: "
        f"{business['fraud_caught_per_day']:,.0f} fraud caught, "
        f"{business['fraud_missed_per_day']:,.0f} missed, "
        f"{business['total_alerts_per_day']:,.0f} total alerts/day"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate fraud-detection models.")
    parser.add_argument("--output-dir", default="results", help="Directory for metrics and plots")
    parser.add_argument("--n-transactions", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-fpr", type=float, default=0.02)
    parser.add_argument("--transactions-per-day", type=int, default=1_000_000)
    args = parser.parse_args()

    results = run_evaluation(
        output_dir=args.output_dir,
        n_transactions=args.n_transactions,
        seed=args.seed,
        max_false_positive_rate=args.max_fpr,
        transactions_per_day=args.transactions_per_day,
    )
    _print_summary(results)


if __name__ == "__main__":
    main()
