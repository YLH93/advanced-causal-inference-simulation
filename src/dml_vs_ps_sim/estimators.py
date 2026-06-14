from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors


Estimator = Callable[[pd.DataFrame, list[str], int], float]
SKLEARN_MAX_SEED = 2**32 - 1


def sklearn_seed(seed: int) -> int:
    """Map a deterministic simulation seed into scikit-learn's valid seed range."""

    return int(seed % SKLEARN_MAX_SEED)


def make_propensity_model(random_state: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=sklearn_seed(random_state),
    )


def make_outcome_model(random_state: int) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=sklearn_seed(random_state),
    )


def estimate_propensity_scores(
    frame: pd.DataFrame,
    covariate_columns: list[str],
    seed: int,
    clip: tuple[float, float] = (0.02, 0.98),
) -> np.ndarray:
    x = frame.loc[:, covariate_columns].to_numpy()
    a = frame["A"].to_numpy()

    if np.unique(a).size < 2:
        return np.full_like(a, fill_value=np.mean(a), dtype=float)

    model = make_propensity_model(seed)
    model.fit(x, a)
    propensity = model.predict_proba(x)[:, 1]
    return np.clip(propensity, clip[0], clip[1])


def estimate_dml(
    frame: pd.DataFrame,
    covariate_columns: list[str],
    seed: int,
    n_splits: int = 5,
) -> float:
    """Partially linear DML ATE estimate with cross-fitted nuisances."""

    x = frame.loc[:, covariate_columns].to_numpy()
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)

    split_count = min(n_splits, max(2, int(np.bincount(a.astype(int)).min())))
    m_hat = np.zeros_like(y, dtype=float)
    e_hat = np.zeros_like(a, dtype=float)
    kfold = KFold(n_splits=split_count, shuffle=True, random_state=sklearn_seed(seed))

    for fold_id, (train_idx, test_idx) in enumerate(kfold.split(x)):
        outcome_model = make_outcome_model(seed + 101 * fold_id)
        treatment_model = make_propensity_model(seed + 211 * fold_id)

        outcome_model.fit(x[train_idx], y[train_idx])
        m_hat[test_idx] = outcome_model.predict(x[test_idx])

        if np.unique(a[train_idx]).size < 2:
            e_hat[test_idx] = np.mean(a[train_idx])
        else:
            treatment_model.fit(x[train_idx], a[train_idx])
            e_hat[test_idx] = treatment_model.predict_proba(x[test_idx])[:, 1]

    e_hat = np.clip(e_hat, 0.02, 0.98)
    residual_a = a - e_hat
    residual_y = y - m_hat
    denominator = float(np.mean(residual_a * residual_a))
    if denominator <= 1e-12:
        return float("nan")
    return float(np.mean(residual_a * residual_y) / denominator)


def estimate_ps_matching(frame: pd.DataFrame, covariate_columns: list[str], seed: int) -> float:
    """Nearest-neighbor propensity score matching with replacement."""

    propensity = estimate_propensity_scores(frame, covariate_columns, seed)
    return estimate_ps_matching_from_propensity(frame, propensity)


def estimate_ps_matching_from_propensity(frame: pd.DataFrame, propensity: np.ndarray) -> float:
    """Nearest-neighbor matching with a supplied propensity score."""

    a = frame["A"].to_numpy()
    y = frame["Y"].to_numpy(dtype=float)

    treated_idx = np.flatnonzero(a == 1)
    control_idx = np.flatnonzero(a == 0)
    if len(treated_idx) == 0 or len(control_idx) == 0:
        return float("nan")

    control_nn = NearestNeighbors(n_neighbors=1)
    control_nn.fit(propensity[control_idx].reshape(-1, 1))
    treated_matches = control_nn.kneighbors(
        propensity[treated_idx].reshape(-1, 1), return_distance=False
    ).ravel()
    att = np.mean(y[treated_idx] - y[control_idx[treated_matches]])

    treated_nn = NearestNeighbors(n_neighbors=1)
    treated_nn.fit(propensity[treated_idx].reshape(-1, 1))
    control_matches = treated_nn.kneighbors(
        propensity[control_idx].reshape(-1, 1), return_distance=False
    ).ravel()
    atc = np.mean(y[treated_idx[control_matches]] - y[control_idx])

    treated_share = len(treated_idx) / len(a)
    return float(treated_share * att + (1.0 - treated_share) * atc)


def estimate_iptw(frame: pd.DataFrame, covariate_columns: list[str], seed: int) -> float:
    propensity = estimate_propensity_scores(frame, covariate_columns, seed)
    return estimate_iptw_from_propensity(frame, propensity)


def estimate_iptw_from_propensity(frame: pd.DataFrame, propensity: np.ndarray) -> float:
    """Stabilized Hájek IPTW ATE with a supplied propensity score."""

    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)

    treated_mean = np.sum(a * y / propensity) / np.sum(a / propensity)
    control_mean = np.sum((1.0 - a) * y / (1.0 - propensity)) / np.sum(
        (1.0 - a) / (1.0 - propensity)
    )
    return float(treated_mean - control_mean)


def estimate_naive_regression(frame: pd.DataFrame, covariate_columns: list[str], seed: int) -> float:
    del covariate_columns, seed
    x = frame.loc[:, ["A"]].to_numpy()
    y = frame["Y"].to_numpy(dtype=float)
    model = LinearRegression()
    model.fit(x, y)
    return float(model.coef_[0])


def estimate_covariate_adjusted_regression(
    frame: pd.DataFrame, covariate_columns: list[str], seed: int
) -> float:
    del seed
    x = frame.loc[:, ["A", *covariate_columns]].to_numpy()
    y = frame["Y"].to_numpy(dtype=float)
    model = LinearRegression()
    model.fit(x, y)
    return float(model.coef_[0])


ESTIMATORS: dict[str, Estimator] = {
    "DML gradient boosting": estimate_dml,
    "PS matching gradient boosting": estimate_ps_matching,
    "IPTW gradient boosting": estimate_iptw,
    "Naive linear regression": estimate_naive_regression,
    "Covariate-adjusted linear regression": estimate_covariate_adjusted_regression,
}


def estimate_all(frame: pd.DataFrame, covariate_columns: list[str], seed: int) -> dict[str, float]:
    propensity = estimate_propensity_scores(frame, covariate_columns, seed + 10_000)
    return {
        "DML gradient boosting": estimate_dml(frame, covariate_columns, seed),
        "PS matching gradient boosting": estimate_ps_matching_from_propensity(frame, propensity),
        "IPTW gradient boosting": estimate_iptw_from_propensity(frame, propensity),
        "Naive linear regression": estimate_naive_regression(frame, covariate_columns, seed),
        "Covariate-adjusted linear regression": estimate_covariate_adjusted_regression(
            frame, covariate_columns, seed
        ),
    }
