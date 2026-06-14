from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


METHOD_NAME = "BART causal model"
BACKEND_NAME = "sklearn_tree_ensemble_approximation"
SKLEARN_MAX_SEED = 2**32 - 1


def _sklearn_seed(seed: int) -> int:
    return int(seed % SKLEARN_MAX_SEED)


def _make_model(seed: int, n_samples: int) -> ExtraTreesRegressor:
    min_samples_leaf = max(1, min(10, n_samples // 20 or 1))
    return ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        bootstrap=True,
        random_state=_sklearn_seed(seed),
        n_jobs=1,
    )


def _top_feature_importance(
    model: ExtraTreesRegressor,
    covariate_columns: list[str],
    top_k: int = 10,
) -> list[dict[str, float | str]]:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return []

    order = np.argsort(importances)[::-1][:top_k]
    return [
        {"feature": covariate_columns[index], "importance": float(importances[index])}
        for index in order
    ]


def _fit_arm_model(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    seed: int,
) -> ExtraTreesRegressor:
    model = _make_model(seed, int(np.sum(mask)))
    model.fit(x[mask], y[mask])
    return model


def estimate_bart(frame: pd.DataFrame, covariate_columns: list[str], seed: int) -> dict[str, Any]:
    """Estimate ATE/CATE with a dependency-light BART-style causal adapter.

    The project does not depend on a native BART implementation, so this uses a
    flexible tree-ensemble T-learner as an explicit runnable approximation.
    """

    required_columns = [*covariate_columns, "A", "Y"]
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"frame is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError("frame must contain at least one row")

    x = frame.loc[:, covariate_columns].to_numpy(dtype=float)
    treatment = frame["A"].to_numpy(dtype=int)
    outcome = frame["Y"].to_numpy(dtype=float)

    treated_mask = treatment == 1
    control_mask = treatment == 0
    treated_n = int(np.sum(treated_mask))
    control_n = int(np.sum(control_mask))

    if treated_n == 0 or control_n == 0:
        return {
            "method": METHOD_NAME,
            "effect_type": "ATE",
            "estimate": float("nan"),
            "cate": None,
            "diagnostics": {
                "bart_backend": BACKEND_NAME,
                "learner": "ExtraTreesRegressor T-learner approximation",
                "n": int(len(frame)),
                "n_covariates": int(len(covariate_columns)),
                "treated_n": treated_n,
                "control_n": control_n,
                "treatment_rate": float(np.mean(treatment)),
                "single_arm_fallback": False,
                "estimable": False,
                "reason": "Cannot estimate ATE without both treated and control observations.",
            },
        }

    treated_model = _fit_arm_model(x, outcome, treated_mask, seed + 101)
    control_model = _fit_arm_model(x, outcome, control_mask, seed + 211)

    mu1 = treated_model.predict(x)
    mu0 = control_model.predict(x)
    cate = np.asarray(mu1 - mu0, dtype=float)
    estimate = float(np.mean(cate))

    diagnostics: dict[str, Any] = {
        "bart_backend": BACKEND_NAME,
        "learner": "ExtraTreesRegressor T-learner approximation",
        "n": int(len(frame)),
        "n_covariates": int(len(covariate_columns)),
        "treated_n": treated_n,
        "control_n": control_n,
        "treatment_rate": float(np.mean(treatment)),
        "single_arm_fallback": False,
        "estimable": True,
        "cate_mean": estimate,
        "cate_sd": float(np.std(cate, ddof=1)) if len(cate) > 1 else 0.0,
        "cate_min": float(np.min(cate)),
        "cate_max": float(np.max(cate)),
        "top_features_treated": _top_feature_importance(treated_model, covariate_columns),
        "top_features_control": _top_feature_importance(control_model, covariate_columns),
    }

    return {
        "method": METHOD_NAME,
        "effect_type": "ATE",
        "estimate": estimate,
        "cate": cate,
        "diagnostics": diagnostics,
    }
