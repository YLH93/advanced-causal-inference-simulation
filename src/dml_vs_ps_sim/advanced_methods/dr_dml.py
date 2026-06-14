from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split

from dml_vs_ps_sim.estimators import (
    sklearn_seed,
)


METHOD_NAME = "Doubly Robust DML"
PROPENSITY_CLIP = (0.02, 0.98)
TUNING_MIN_OUTCOME_ROWS = 80
TUNING_MIN_PROPENSITY_CLASS_ROWS = 50
OUTCOME_PROFILES: dict[str, dict[str, float | int]] = {
    "conservative": {
        "n_estimators": 80,
        "learning_rate": 0.04,
        "max_depth": 2,
        "min_samples_leaf": 20,
        "subsample": 0.8,
    },
    "balanced": {
        "n_estimators": 120,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_samples_leaf": 10,
        "subsample": 0.8,
    },
    "expressive": {
        "n_estimators": 160,
        "learning_rate": 0.04,
        "max_depth": 3,
        "min_samples_leaf": 5,
        "subsample": 0.8,
    },
}
PROPENSITY_PROFILES = OUTCOME_PROFILES


def _constant_prediction(value: float, size: int) -> np.ndarray:
    return np.full(size, float(value), dtype=float)


def _fit_predict_outcome(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    seed: int,
    fallback: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a fold-specific outcome model, falling back for tiny treatment arms."""

    if train_y.size < 2:
        return _constant_prediction(fallback, test_x.shape[0]), {
            "used_fallback": True,
            "selected_profile": "fallback_mean",
            "validation_loss": float("nan"),
        }

    profile_name, validation_loss = _select_outcome_profile(train_x, train_y, seed)
    model = _make_outcome_model(seed, profile_name)
    model.fit(train_x, train_y)
    return model.predict(test_x).astype(float), {
        "used_fallback": False,
        "selected_profile": profile_name,
        "validation_loss": validation_loss,
    }


def _fit_predict_propensity(
    train_x: np.ndarray,
    train_a: np.ndarray,
    test_x: np.ndarray,
    seed: int,
    fallback: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if np.unique(train_a).size < 2:
        return _constant_prediction(fallback, test_x.shape[0]), {
            "used_fallback": True,
            "selected_profile": "fallback_rate",
            "validation_loss": float("nan"),
        }

    profile_name, validation_loss = _select_propensity_profile(train_x, train_a, seed)
    model = _make_propensity_model(seed, profile_name)
    model.fit(train_x, train_a)
    return model.predict_proba(test_x)[:, 1].astype(float), {
        "used_fallback": False,
        "selected_profile": profile_name,
        "validation_loss": validation_loss,
    }


def estimate_dr_dml(
    frame: pd.DataFrame,
    covariate_columns: list[str],
    seed: int,
    n_splits: int = 5,
    n_repeats: int = 3,
    normalize_ipw: bool = True,
) -> dict[str, Any]:
    """Cross-fitted doubly robust DML ATE estimator using the AIPW score.

    The nuisance models are mu1(X), mu0(X), and e(X), fit on held-out folds with
    the same gradient boosting factories used by the main simulation package.
    Repeated cross-fitting averages orthogonal scores over multiple independent
    sample splits to reduce split-induced Monte Carlo noise.
    """

    x = frame.loc[:, covariate_columns].to_numpy(dtype=float)
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)

    class_counts = np.bincount(a.astype(int), minlength=2)
    treated_count = int(class_counts[1])
    control_count = int(class_counts[0])
    n_obs = int(y.size)
    treated_share = float(np.mean(a)) if n_obs else float("nan")

    diagnostics: dict[str, Any] = {
        "n_obs": n_obs,
        "n_covariates": int(x.shape[1]),
        "requested_n_splits": int(n_splits),
        "requested_n_repeats": int(n_repeats),
        "normalize_ipw": bool(normalize_ipw),
        "treated_count": treated_count,
        "control_count": control_count,
        "treated_share": treated_share,
        "propensity_clip": PROPENSITY_CLIP,
        "nuisance_strategy": "validation_selected_gradient_boosting",
    }

    if treated_count == 0 or control_count == 0 or n_obs < 2:
        diagnostics["reason"] = "Cannot estimate ATE without both treatment groups."
        return {
            "method": METHOD_NAME,
            "effect_type": "ATE",
            "estimate": float("nan"),
            "cate": None,
            "diagnostics": diagnostics,
        }

    split_count = min(max(2, int(n_splits)), treated_count, control_count)
    diagnostics["n_splits"] = int(split_count)
    repeat_count = max(1, int(n_repeats))
    diagnostics["n_repeats"] = int(repeat_count)

    repeat_outputs = [
        _crossfit_once(
            x=x,
            a=a,
            y=y,
            seed=seed + 100_003 * repeat_id,
            split_count=split_count,
            treated_share=treated_share,
            normalize_ipw=normalize_ipw,
        )
        for repeat_id in range(repeat_count)
    ]
    scores = np.vstack([output["score"] for output in repeat_outputs])
    cates = np.vstack([output["cate"] for output in repeat_outputs])
    propensities = np.vstack([output["propensity"] for output in repeat_outputs])

    aipw_score = np.mean(scores, axis=0)
    cate = np.mean(cates, axis=0)
    repeat_estimates = [float(np.mean(output["score"])) for output in repeat_outputs]
    estimate = float(np.mean(repeat_estimates))

    fallback_mu1_folds = sum(int(output["fallback_mu1_folds"]) for output in repeat_outputs)
    fallback_mu0_folds = sum(int(output["fallback_mu0_folds"]) for output in repeat_outputs)
    fallback_propensity_folds = sum(
        int(output["fallback_propensity_folds"]) for output in repeat_outputs
    )
    mu1_losses = _flatten_numeric_lists(repeat_outputs, "mu1_validation_losses")
    mu0_losses = _flatten_numeric_lists(repeat_outputs, "mu0_validation_losses")
    propensity_losses = _flatten_numeric_lists(repeat_outputs, "propensity_validation_losses")
    treated_weight_means = _flatten_numeric_lists(repeat_outputs, "treated_weight_mean")
    control_weight_means = _flatten_numeric_lists(repeat_outputs, "control_weight_mean")
    selected_profiles = {
        "mu1": _count_profiles(repeat_outputs, "mu1_profiles"),
        "mu0": _count_profiles(repeat_outputs, "mu0_profiles"),
        "propensity": _count_profiles(repeat_outputs, "propensity_profiles"),
    }

    diagnostics.update(
        {
            "propensity_min": float(np.min(propensities)),
            "propensity_max": float(np.max(propensities)),
            "propensity_mean": float(np.mean(propensities)),
            "cate_mean": float(np.mean(cate)),
            "repeat_estimates": repeat_estimates,
            "repeat_estimate_sd": (
                float(np.std(repeat_estimates, ddof=1)) if repeat_count > 1 else 0.0
            ),
            "score_sd": float(np.std(aipw_score, ddof=1)) if n_obs > 1 else float("nan"),
            "standard_error": (
                float(np.std(aipw_score, ddof=1) / np.sqrt(n_obs))
                if n_obs > 1
                else float("nan")
            ),
            "fallback_mu1_folds": int(fallback_mu1_folds),
            "fallback_mu0_folds": int(fallback_mu0_folds),
            "fallback_propensity_folds": int(fallback_propensity_folds),
            "treated_weight_mean": _nanmean_or_nan(treated_weight_means),
            "control_weight_mean": _nanmean_or_nan(control_weight_means),
            "selected_nuisance_profiles": selected_profiles,
            "mu1_validation_rmse_mean": _nanmean_or_nan(mu1_losses),
            "mu0_validation_rmse_mean": _nanmean_or_nan(mu0_losses),
            "propensity_validation_log_loss_mean": _nanmean_or_nan(propensity_losses),
        }
    )

    return {
        "method": METHOD_NAME,
        "effect_type": "ATE",
        "estimate": estimate,
        "cate": cate,
        "diagnostics": diagnostics,
    }


def _crossfit_once(
    x: np.ndarray,
    a: np.ndarray,
    y: np.ndarray,
    seed: int,
    split_count: int,
    treated_share: float,
    normalize_ipw: bool,
) -> dict[str, Any]:
    n_obs = int(y.size)
    mu1_hat = np.zeros(n_obs, dtype=float)
    mu0_hat = np.zeros(n_obs, dtype=float)
    e_hat = np.zeros(n_obs, dtype=float)
    fallback_mu1 = float(np.mean(y[a == 1.0]))
    fallback_mu0 = float(np.mean(y[a == 0.0]))
    fallback_mu1_folds = 0
    fallback_mu0_folds = 0
    fallback_propensity_folds = 0
    mu1_validation_losses: list[float] = []
    mu0_validation_losses: list[float] = []
    propensity_validation_losses: list[float] = []
    mu1_profiles: list[str] = []
    mu0_profiles: list[str] = []
    propensity_profiles: list[str] = []

    splitter = StratifiedKFold(
        n_splits=split_count,
        shuffle=True,
        random_state=sklearn_seed(seed),
    )

    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(x, a.astype(int))):
        train_a = a[train_idx]
        treated_train_idx = train_idx[train_a == 1.0]
        control_train_idx = train_idx[train_a == 0.0]

        mu1_pred, mu1_info = _fit_predict_outcome(
            x[treated_train_idx],
            y[treated_train_idx],
            x[test_idx],
            seed + 1_001 * fold_id + 11,
            fallback_mu1,
        )
        mu0_pred, mu0_info = _fit_predict_outcome(
            x[control_train_idx],
            y[control_train_idx],
            x[test_idx],
            seed + 1_001 * fold_id + 23,
            fallback_mu0,
        )
        propensity_pred, propensity_info = _fit_predict_propensity(
            x[train_idx],
            train_a,
            x[test_idx],
            seed + 1_001 * fold_id + 37,
            treated_share,
        )

        mu1_hat[test_idx] = mu1_pred
        mu0_hat[test_idx] = mu0_pred
        e_hat[test_idx] = propensity_pred
        fallback_mu1_folds += int(mu1_info["used_fallback"])
        fallback_mu0_folds += int(mu0_info["used_fallback"])
        fallback_propensity_folds += int(propensity_info["used_fallback"])
        mu1_validation_losses.append(float(mu1_info["validation_loss"]))
        mu0_validation_losses.append(float(mu0_info["validation_loss"]))
        propensity_validation_losses.append(float(propensity_info["validation_loss"]))
        mu1_profiles.append(str(mu1_info["selected_profile"]))
        mu0_profiles.append(str(mu0_info["selected_profile"]))
        propensity_profiles.append(str(propensity_info["selected_profile"]))

    e_hat = np.clip(e_hat, PROPENSITY_CLIP[0], PROPENSITY_CLIP[1])
    cate = mu1_hat - mu0_hat
    treated_weight = a / e_hat
    control_weight = (1.0 - a) / (1.0 - e_hat)
    if normalize_ipw:
        treated_scale = float(np.mean(treated_weight))
        control_scale = float(np.mean(control_weight))
    else:
        treated_scale = 1.0
        control_scale = 1.0
    score = (
        cate
        + treated_weight * (y - mu1_hat) / treated_scale
        - control_weight * (y - mu0_hat) / control_scale
    )

    return {
        "score": score,
        "cate": cate,
        "propensity": e_hat,
        "treated_weight_mean": float(np.mean(treated_weight)),
        "control_weight_mean": float(np.mean(control_weight)),
        "fallback_mu1_folds": fallback_mu1_folds,
        "fallback_mu0_folds": fallback_mu0_folds,
        "fallback_propensity_folds": fallback_propensity_folds,
        "mu1_validation_losses": mu1_validation_losses,
        "mu0_validation_losses": mu0_validation_losses,
        "propensity_validation_losses": propensity_validation_losses,
        "mu1_profiles": mu1_profiles,
        "mu0_profiles": mu0_profiles,
        "propensity_profiles": propensity_profiles,
    }


def _make_outcome_model(seed: int, profile_name: str) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        **OUTCOME_PROFILES[profile_name],
        random_state=sklearn_seed(seed),
    )


def _make_propensity_model(seed: int, profile_name: str) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        **PROPENSITY_PROFILES[profile_name],
        random_state=sklearn_seed(seed),
    )


def _select_outcome_profile(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[str, float]:
    if len(y) < TUNING_MIN_OUTCOME_ROWS:
        return "balanced", float("nan")

    inner_train_x, valid_x, inner_train_y, valid_y = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=sklearn_seed(seed),
    )
    best_profile = "balanced"
    best_loss = float("inf")
    for offset, profile_name in enumerate(OUTCOME_PROFILES):
        model = _make_outcome_model(seed + 31 * offset, profile_name)
        model.fit(inner_train_x, inner_train_y)
        predictions = model.predict(valid_x)
        loss = float(np.sqrt(mean_squared_error(valid_y, predictions)))
        if loss < best_loss:
            best_profile = profile_name
            best_loss = loss
    return best_profile, best_loss


def _select_propensity_profile(x: np.ndarray, a: np.ndarray, seed: int) -> tuple[str, float]:
    class_counts = np.bincount(a.astype(int), minlength=2)
    if int(class_counts.min()) < TUNING_MIN_PROPENSITY_CLASS_ROWS:
        return "balanced", float("nan")

    inner_train_x, valid_x, inner_train_a, valid_a = train_test_split(
        x,
        a,
        test_size=0.25,
        stratify=a.astype(int),
        random_state=sklearn_seed(seed),
    )
    best_profile = "balanced"
    best_loss = float("inf")
    for offset, profile_name in enumerate(PROPENSITY_PROFILES):
        model = _make_propensity_model(seed + 37 * offset, profile_name)
        model.fit(inner_train_x, inner_train_a)
        probabilities = np.clip(model.predict_proba(valid_x)[:, 1], 0.001, 0.999)
        loss = float(log_loss(valid_a, probabilities, labels=[0, 1]))
        if loss < best_loss:
            best_profile = profile_name
            best_loss = loss
    return best_profile, best_loss


def _flatten_numeric_lists(outputs: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for output in outputs:
        output_value = output[key]
        if isinstance(output_value, list | tuple | np.ndarray):
            values.extend(float(value) for value in output_value)
        else:
            values.append(float(output_value))
    return values


def _nanmean_or_nan(values: list[float]) -> float:
    finite_values = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if finite_values.size == 0:
        return float("nan")
    return float(np.mean(finite_values))


def _count_profiles(outputs: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for output in outputs:
        for profile in output[key]:
            counts[str(profile)] = counts.get(str(profile), 0) + 1
    return counts
