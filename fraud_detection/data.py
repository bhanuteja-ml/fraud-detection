"""Synthetic transaction generation and chronological splitting.

The generator is intentionally transparent: every feature is available at
transaction-scoring time, the fraud signal is a noisy function of those
features, and an unobserved random effect prevents the problem from becoming
deterministic. That last point matters. Real fraud is not perfectly separable
from the fields a model can see, so a useful portfolio dataset should not be
either.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET_COLUMN = "is_fraud"

CATEGORICAL_FEATURES = ["merchant_category", "channel"]

NUMERIC_FEATURES = [
    "amount",
    "hour",
    "is_night",
    "device_risk_score",
    "merchant_risk_score",
    "account_age_days",
    "txn_count_1h",
    "txn_count_24h",
    "customer_avg_amount_30d",
    "amount_zscore_30d",
    "distance_from_home_km",
    "is_new_device",
    "is_international",
    "failed_attempts_24h",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class DataSplit:
    """Chronological train/validation/test partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def _calibrate_intercept(logits_without_intercept: np.ndarray, target_rate: float) -> float:
    """Find an intercept whose mean sigmoid probability equals ``target_rate``.

    Binary search keeps the expected positive rate close to the requested base
    rate before Bernoulli sampling. The realized rate will still vary slightly
    because labels are sampled rather than assigned by quota.
    """

    low, high = -30.0, 10.0
    for _ in range(80):
        midpoint = (low + high) / 2.0
        probabilities = 1.0 / (1.0 + np.exp(-(logits_without_intercept + midpoint)))
        if probabilities.mean() < target_rate:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def generate_transactions(
    n_transactions: int = 200_000,
    *,
    seed: int = 42,
    target_fraud_rate: float = 0.01,
    start_date: str = "2025-01-01",
) -> pd.DataFrame:
    """Generate deterministic synthetic card transactions.

    Fraud probability depends on amount behaviour, velocity, device and
    merchant risk, geography, channel, merchant category, and a latent random
    effect that is deliberately not exposed as a feature. The latent term is
    the model's irreducible uncertainty: it mimics information a production
    system does not observe at scoring time.
    """

    if n_transactions <= 0:
        raise ValueError("n_transactions must be positive")
    if not 0.0 < target_fraud_rate < 0.5:
        raise ValueError("target_fraud_rate must be between 0 and 0.5")

    rng = np.random.default_rng(seed)

    # Roughly 200k transactions over 180 days. Exponential gaps create
    # realistic bursts while keeping timestamps strictly increasing.
    mean_gap_seconds = (180 * 24 * 60 * 60) / n_transactions
    gaps = rng.exponential(mean_gap_seconds, size=n_transactions)
    timestamps = pd.Timestamp(start_date) + pd.to_timedelta(np.cumsum(gaps), unit="s")
    hour = timestamps.hour.to_numpy()
    is_night = ((hour >= 0) & (hour <= 5)).astype(int)

    amount = np.clip(rng.lognormal(mean=np.log(55.0), sigma=0.9, size=n_transactions), 1.0, 5_000.0)
    customer_avg_amount_30d = np.clip(
        rng.lognormal(mean=np.log(60.0), sigma=0.65, size=n_transactions), 5.0, 2_500.0
    )
    amount_zscore_30d = (
        (np.log(amount) - np.log(customer_avg_amount_30d)) / 0.8
        + rng.normal(0.0, 0.35, size=n_transactions)
    )

    merchant_categories = np.array(
        [
            "grocery",
            "retail",
            "travel",
            "electronics",
            "digital_goods",
            "restaurants",
            "crypto",
            "other",
        ]
    )
    merchant_category = rng.choice(
        merchant_categories,
        size=n_transactions,
        p=[0.22, 0.20, 0.08, 0.12, 0.12, 0.16, 0.03, 0.07],
    )

    channels = np.array(["online", "point_of_sale", "mobile", "atm"])
    channel = rng.choice(channels, size=n_transactions, p=[0.45, 0.40, 0.10, 0.05])

    device_risk_score = rng.beta(2.0, 5.0, size=n_transactions)
    merchant_risk_score = rng.beta(2.0, 6.0, size=n_transactions)
    account_age_days = np.clip(rng.gamma(shape=2.0, scale=500.0, size=n_transactions), 1, 3_650)
    txn_count_1h = np.clip(rng.poisson(0.7, size=n_transactions), 0, 20)
    txn_count_24h = np.clip(txn_count_1h + rng.poisson(2.0, size=n_transactions), 0, 60)
    distance_from_home_km = np.clip(
        rng.lognormal(mean=np.log(5.0), sigma=1.2, size=n_transactions), 0.0, 12_000.0
    )
    is_new_device = rng.binomial(1, 0.08, size=n_transactions)
    is_international = rng.binomial(1, 0.04, size=n_transactions)
    failed_attempts_24h = np.clip(rng.poisson(0.15, size=n_transactions), 0, 10)

    category_effect = pd.Series(merchant_category).map(
        {
            "grocery": -0.20,
            "retail": 0.05,
            "travel": 0.20,
            "electronics": 0.30,
            "digital_goods": 0.45,
            "restaurants": -0.05,
            "crypto": 0.80,
            "other": 0.10,
        }
    ).to_numpy(dtype=float)
    channel_effect = pd.Series(channel).map(
        {"online": 0.35, "point_of_sale": -0.10, "mobile": 0.15, "atm": 0.20}
    ).to_numpy(dtype=float)

    distance_signal = np.log1p(distance_from_home_km)
    distance_signal = (distance_signal - distance_signal.mean()) / distance_signal.std()
    account_age_signal = np.log1p(account_age_days)
    account_age_signal = (account_age_signal - account_age_signal.mean()) / account_age_signal.std()

    latent_unobserved_effect = rng.normal(0.0, 0.35, size=n_transactions)
    # Mild interactions and threshold effects: fraud often shows up as a
    # combination (velocity burst plus unusual amount, very risky device)
    # rather than as one field crossing a line on its own.
    velocity_burst = ((txn_count_1h >= 3) & (amount_zscore_30d > 1.0)).astype(float)
    very_risky_device = (device_risk_score > 0.7).astype(float)
    signal = (
        0.92 * np.clip(amount_zscore_30d, -3.0, 4.0)
        + 0.55 * (np.abs(amount_zscore_30d) > 2.0)
        + 2.30 * device_risk_score
        + 1.35 * merchant_risk_score
        + 0.95 * np.log1p(txn_count_1h)
        + 0.50 * np.log1p(txn_count_24h)
        + 1.30 * is_new_device
        + 0.85 * failed_attempts_24h
        + 0.60 * distance_signal
        + 0.95 * is_international
        + 0.50 * is_night
        - 0.32 * account_age_signal
        + 0.95 * device_risk_score * is_new_device
        + 0.85 * velocity_burst
        + 0.65 * very_risky_device
        + 1.7 * category_effect
        + 1.7 * channel_effect
    )
    logits_without_intercept = 1.12 * signal + latent_unobserved_effect

    intercept = _calibrate_intercept(logits_without_intercept, target_fraud_rate)
    fraud_probability = 1.0 / (1.0 + np.exp(-(logits_without_intercept + intercept)))
    is_fraud = rng.binomial(1, fraud_probability)

    return pd.DataFrame(
        {
            "transaction_id": np.arange(1, n_transactions + 1),
            "timestamp": timestamps,
            "amount": np.round(amount, 2),
            "hour": hour,
            "is_night": is_night,
            "merchant_category": merchant_category,
            "channel": channel,
            "device_risk_score": device_risk_score,
            "merchant_risk_score": merchant_risk_score,
            "account_age_days": np.round(account_age_days).astype(int),
            "txn_count_1h": txn_count_1h.astype(int),
            "txn_count_24h": txn_count_24h.astype(int),
            "customer_avg_amount_30d": np.round(customer_avg_amount_30d, 2),
            "amount_zscore_30d": amount_zscore_30d,
            "distance_from_home_km": distance_from_home_km,
            "is_new_device": is_new_device.astype(int),
            "is_international": is_international.astype(int),
            "failed_attempts_24h": failed_attempts_24h.astype(int),
            TARGET_COLUMN: is_fraud.astype(int),
        }
    )


def split_by_time(
    transactions: pd.DataFrame,
    *,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> DataSplit:
    """Split chronologically into train, validation, and test sets.

    A random split would let the model train on transactions from after some
    test transactions. Production fraud models never get that advantage, so the
    split preserves time order: train on the past, choose thresholds on the
    next period, and report final metrics on a later period.
    """

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train and validation fractions must leave a test set")

    ordered = transactions.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    train_end = int(len(ordered) * train_fraction)
    validation_end = train_end + int(len(ordered) * validation_fraction)

    return DataSplit(
        train=ordered.iloc[:train_end].copy(),
        validation=ordered.iloc[train_end:validation_end].copy(),
        test=ordered.iloc[validation_end:].copy(),
    )
