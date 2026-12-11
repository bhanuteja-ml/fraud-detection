"""Model pipelines for fraud classification.

Preprocessing lives inside each sklearn Pipeline. That is not ceremony: if
scaling or one-hot categories were fit on all rows before splitting, test-period
information would leak into training. The pipeline makes the leakage-safe path
the default path.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_detection.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    """Build the shared preprocessing step for numeric/categorical features."""

    numeric_step: object = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_step, NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_models(*, seed: int = 42) -> dict[str, Pipeline]:
    """Return the baseline and gradient-boosting pipelines.

    Neither model uses class weights. With a threshold selected explicitly on
    validation data, preserving the natural base rate keeps predicted
    probabilities closer to calibrated probabilities and makes the calibration
    analysis meaningful.
    """

    logistic_regression = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=True)),
            (
                "model",
                LogisticRegression(
                    max_iter=1_000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )

    hist_gradient_boosting = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.06,
                    max_iter=250,
                    max_leaf_nodes=31,
                    min_samples_leaf=40,
                    l2_regularization=0.05,
                    random_state=seed,
                ),
            ),
        ]
    )

    return {
        "logistic_regression": logistic_regression,
        "hist_gradient_boosting": hist_gradient_boosting,
    }
