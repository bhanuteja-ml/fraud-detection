import numpy as np

from fraud_detection.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_transactions, split_by_time
from fraud_detection.train import build_models


def test_pipelines_train_and_predict_probabilities() -> None:
    transactions = generate_transactions(8_000, seed=99)
    split = split_by_time(transactions)
    models = build_models(seed=99)

    assert set(models) == {"logistic_regression", "hist_gradient_boosting"}

    for model in models.values():
        model.fit(split.train[FEATURE_COLUMNS], split.train[TARGET_COLUMN])
        probabilities = model.predict_proba(split.test[FEATURE_COLUMNS])[:, 1]

        assert probabilities.shape == (len(split.test),)
        assert np.isfinite(probabilities).all()
        assert probabilities.min() >= 0.0
        assert probabilities.max() <= 1.0
