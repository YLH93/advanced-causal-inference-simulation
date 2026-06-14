from __future__ import annotations

import math

from dml_vs_ps_sim.dgp import generate_dataset
from dml_vs_ps_sim.advanced_methods.regular_dml import estimate_regular_dml


def test_regular_dml_returns_finite_ate_result() -> None:
    simulated = generate_dataset(n=120, seed=123)

    result = estimate_regular_dml(
        simulated.frame,
        simulated.covariate_columns,
        seed=456,
        n_splits=3,
    )

    assert result["method"] == "Regular DML"
    assert result["effect_type"] == "ATE"
    assert result["cate"] is None
    assert math.isfinite(result["estimate"])
    assert result["diagnostics"]["n"] == 120
    assert result["diagnostics"]["n_covariates"] == 100
    assert result["diagnostics"]["n_splits"] == 3


def test_regular_dml_accepts_large_sklearn_seed() -> None:
    simulated = generate_dataset(n=120, seed=10_020_300_510)

    result = estimate_regular_dml(
        simulated.frame,
        simulated.covariate_columns,
        seed=10_020_300_510,
        n_splits=3,
    )

    assert math.isfinite(result["estimate"])
    assert 0.02 <= result["diagnostics"]["propensity_min"]
    assert result["diagnostics"]["propensity_max"] <= 0.98


def test_regular_dml_returns_nan_when_single_treatment_arm() -> None:
    simulated = generate_dataset(n=120, seed=789)
    frame = simulated.frame.copy()
    frame["A"] = 0

    result = estimate_regular_dml(
        frame,
        simulated.covariate_columns,
        seed=101112,
        n_splits=3,
    )

    assert math.isnan(result["estimate"])
    assert result["diagnostics"]["estimable"] is False
    assert result["diagnostics"]["treated_count"] == 0
    assert result["diagnostics"]["control_count"] == len(frame)
    assert "both treated and control" in result["diagnostics"]["reason"]
