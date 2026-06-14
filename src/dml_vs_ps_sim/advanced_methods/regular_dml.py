from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from dml_vs_ps_sim.estimators import make_outcome_model, make_propensity_model, sklearn_seed


def estimate_regular_dml(
    frame: pd.DataFrame,
    covariate_columns: list[str],
    seed: int,
    n_splits: int = 5,
) -> dict[str, object]:
    """Estimate a partially linear DML ATE with cross-fitted nuisances."""

    x = frame.loc[:, covariate_columns].to_numpy()
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)

    diagnostics: dict[str, object] = {
        "n": int(len(frame)),
        "n_covariates": int(len(covariate_columns)),
        "requested_n_splits": int(n_splits),
        "treatment_rate": float(np.mean(a)) if len(a) else float("nan"),
    }

    if len(frame) < 2:
        diagnostics.update(
            {
                "n_splits": 0,
                "propensity_min": float("nan"),
                "propensity_mean": float("nan"),
                "propensity_max": float("nan"),
                "residual_treatment_variance": float("nan"),
                "outcome_residual_sd": float("nan"),
                "fold_sizes": [],
            }
        )
        return _result(float("nan"), diagnostics)

    treatment_counts = np.bincount(a.astype(int), minlength=2)
    control_count = int(treatment_counts[0])
    treated_count = int(treatment_counts[1])
    diagnostics.update(
        {
            "treated_count": treated_count,
            "control_count": control_count,
        }
    )
    if treated_count == 0 or control_count == 0:
        diagnostics.update(
            {
                "n_splits": 0,
                "propensity_min": float("nan"),
                "propensity_mean": float("nan"),
                "propensity_max": float("nan"),
                "residual_treatment_variance": float("nan"),
                "outcome_residual_sd": float("nan"),
                "fold_sizes": [],
                "estimable": False,
                "reason": "Cannot estimate ATE without both treated and control observations.",
            }
        )
        return _result(float("nan"), diagnostics)

    min_treatment_count = int(treatment_counts.min())
    split_count = min(int(n_splits), max(2, min_treatment_count), len(frame))
    split_count = max(2, split_count)

    m_hat = np.zeros_like(y, dtype=float)
    e_hat = np.zeros_like(a, dtype=float)
    fold_sizes: list[int] = []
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

        fold_sizes.append(int(len(test_idx)))

    e_hat = np.clip(e_hat, 0.02, 0.98)
    residual_a = a - e_hat
    residual_y = y - m_hat
    denominator = float(np.mean(residual_a * residual_a))
    estimate = (
        float(np.mean(residual_a * residual_y) / denominator)
        if denominator > 1e-12
        else float("nan")
    )

    diagnostics.update(
        {
            "n_splits": int(split_count),
            "propensity_min": float(np.min(e_hat)),
            "propensity_mean": float(np.mean(e_hat)),
            "propensity_max": float(np.max(e_hat)),
            "residual_treatment_variance": denominator,
            "outcome_residual_sd": float(np.std(residual_y, ddof=1)),
            "fold_sizes": fold_sizes,
        }
    )
    return _result(estimate, diagnostics)


def _result(estimate: float, diagnostics: dict[str, object]) -> dict[str, object]:
    return {
        "method": "Regular DML",
        "effect_type": "ATE",
        "estimate": estimate,
        "cate": None,
        "diagnostics": diagnostics,
    }
