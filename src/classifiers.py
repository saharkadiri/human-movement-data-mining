"""Shared classifier factories for full-feature and PCA runs.

This module is the single source of truth for Logistic Regression settings.
Keeping the estimator identical makes full-feature and PCA comparisons differ
only by the PCA feature transformation.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


RANDOM_STATE = 42
LR_MAX_ITER = 5000
LR_TOL = 1e-4
LR_C_GRID = [0.1, 1.0, 10.0]
RF_PARAM_GRID = [
    {"n_estimators": [50], "max_depth": [10], "min_samples_leaf": [1]},
    {"n_estimators": [100], "max_depth": [10], "min_samples_leaf": [5]},
    {"n_estimators": [50], "max_depth": [20], "min_samples_leaf": [5]},
    {"n_estimators": [100], "max_depth": [20], "min_samples_leaf": [1]},
]


def make_logistic_regression() -> LogisticRegression:
    """Create the common multinomial Logistic Regression estimator."""
    return LogisticRegression(
        solver="lbfgs",
        max_iter=LR_MAX_ITER,
        tol=LR_TOL,
        random_state=RANDOM_STATE,
    )


def make_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
