import pandas as pd
import pytest

from fraud_detection.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_transactions, split_by_time


def test_generation_shape_columns_and_positive_rate() -> None:
    transactions = generate_transactions(20_000, seed=7)

    assert len(transactions) == 20_000
    assert set(FEATURE_COLUMNS).issubset(transactions.columns)
    assert TARGET_COLUMN in transactions.columns
    assert transactions["timestamp"].is_monotonic_increasing
    assert 0.005 <= transactions[TARGET_COLUMN].mean() <= 0.015


def test_generation_is_deterministic_for_a_seed() -> None:
    first = generate_transactions(1_000, seed=123)
    second = generate_transactions(1_000, seed=123)

    pd.testing.assert_frame_equal(first, second)


def test_generation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        generate_transactions(0)
    with pytest.raises(ValueError):
        generate_transactions(100, target_fraud_rate=0.0)


def test_split_by_time_is_chronological_and_complete() -> None:
    transactions = generate_transactions(10_000, seed=11)
    split = split_by_time(transactions)

    assert len(split.train) == 6_000
    assert len(split.validation) == 2_000
    assert len(split.test) == 2_000
    assert split.train["timestamp"].max() < split.validation["timestamp"].min()
    assert split.validation["timestamp"].max() < split.test["timestamp"].min()
    assert len(split.train) + len(split.validation) + len(split.test) == len(transactions)
