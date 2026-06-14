from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from dml_vs_ps_sim.estimators import make_outcome_model, make_propensity_model


DEFAULT_PROPENSITY_CLIP = (0.02, 0.98)


def _fit_propensity(
    x: np.ndarray,
    a: np.ndarray,
    seed: int,
    clip: tuple[float, float],
) -> np.ndarray:
    if np.unique(a).size < 2:
        return np.clip(np.full(a.shape, np.mean(a), dtype=float), clip[0], clip[1])

    model = make_propensity_model(seed)
    model.fit(x, a)
    propensity = model.predict_proba(x)[:, 1]
    return np.clip(propensity, clip[0], clip[1])


def _fit_arm_outcome(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    seed: int,
) -> np.ndarray:
    if int(mask.sum()) == 0:
        return np.full(y.shape, np.nan, dtype=float)

    model = make_outcome_model(seed)
    model.fit(x[mask], y[mask])
    return model.predict(x)


def estimate_aiptw(
    frame: pd.DataFrame,
    covariate_columns: list[str],
    seed: int,
    clip: tuple[float, float] = DEFAULT_PROPENSITY_CLIP,
) -> dict[str, Any]:
    """Estimate the ATE with non-cross-fitted augmented IPTW/AIPW.

    The estimator fits one gradient-boosted propensity model and separate
    gradient-boosted outcome regressions among treated and control units.
    """

    x = frame.loc[:, covariate_columns].to_numpy()
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)

    treated_mask = a == 1.0
    control_mask = a == 0.0
    propensity = _fit_propensity(x, a, seed + 10_000, clip)
    mu1 = _fit_arm_outcome(x, y, treated_mask, seed + 20_000)
    mu0 = _fit_arm_outcome(x, y, control_mask, seed + 30_000)

    cate = mu1 - mu0
    aipw_scores = cate + treated_mask * (y - mu1) / propensity - control_mask * (
        y - mu0
    ) / (1.0 - propensity)
    estimate = float(np.mean(aipw_scores))

    diagnostics = {
        "n": int(len(frame)),
        "treated_count": int(treated_mask.sum()),
        "control_count": int(control_mask.sum()),
        "treatment_rate": float(np.mean(a)),
        "propensity_clip_lower": float(clip[0]),
        "propensity_clip_upper": float(clip[1]),
        "propensity_min": float(np.min(propensity)),
        "propensity_max": float(np.max(propensity)),
        "propensity_mean": float(np.mean(propensity)),
        "propensity_clipped_fraction": float(
            np.mean((propensity <= clip[0]) | (propensity >= clip[1]))
        ),
        "mean_mu1": float(np.mean(mu1)),
        "mean_mu0": float(np.mean(mu0)),
        "mean_cate": float(np.mean(cate)),
        "finite": bool(np.isfinite(estimate) and np.all(np.isfinite(cate))),
    }

    return {
        "method": "Augmented IPTW",
        "effect_type": "ATE",
        "estimate": estimate,
        "cate": cate,
        "diagnostics": diagnostics,
    }
