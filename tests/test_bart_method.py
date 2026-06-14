from __future__ import annotations

import math

import numpy as np

from dml_vs_ps_sim.advanced_methods.bart import BACKEND_NAME, METHOD_NAME, estimate_bart
from dml_vs_ps_sim.dgp import generate_dataset


def test_estimate_bart_returns_finite_ate_and_cate() -> None:
    simulated = generate_dataset(n=120, seed=321)

    result = estimate_bart(simulated.frame, simulated.covariate_columns, seed=654)

    assert result["method"] == METHOD_NAME
    assert result["effect_type"] == "ATE"
    assert math.isfinite(result["estimate"])

    cate = result["cate"]
    assert isinstance(cate, np.ndarray)
    assert cate.shape == (len(simulated.frame),)
    assert np.all(np.isfinite(cate))

    diagnostics = result["diagnostics"]
    assert diagnostics["bart_backend"] == BACKEND_NAME
    assert diagnostics["treated_n"] + diagnostics["control_n"] == len(simulated.frame)
    assert diagnostics["n_covariates"] == len(simulated.covariate_columns)


def test_estimate_bart_accepts_large_seed() -> None:
    simulated = generate_dataset(n=100, seed=10_020_300_510)

    result = estimate_bart(
        simulated.frame,
        simulated.covariate_columns,
        seed=10_020_300_510,
    )

    assert math.isfinite(result["estimate"])
    assert np.all(np.isfinite(result["cate"]))


def test_estimate_bart_returns_nan_when_single_treatment_arm() -> None:
    simulated = generate_dataset(n=100, seed=987)
    frame = simulated.frame.copy()
    frame["A"] = 0

    result = estimate_bart(
        frame,
        simulated.covariate_columns,
        seed=654,
    )

    assert math.isnan(result["estimate"])
    assert result["cate"] is None
    assert result["diagnostics"]["estimable"] is False
    assert result["diagnostics"]["single_arm_fallback"] is False
    assert result["diagnostics"]["treated_n"] == 0
    assert result["diagnostics"]["control_n"] == len(frame)
    assert "both treated and control" in result["diagnostics"]["reason"]
