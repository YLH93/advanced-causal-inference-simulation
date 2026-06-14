from __future__ import annotations

import math

import numpy as np

from dml_vs_ps_sim.advanced_methods.dr_dml import estimate_dr_dml
from dml_vs_ps_sim.dgp import generate_dataset


def test_dr_dml_returns_finite_ate_smoke() -> None:
    simulated = generate_dataset(n=160, seed=20260513)

    result = estimate_dr_dml(
        simulated.frame,
        simulated.covariate_columns,
        seed=918_273,
        n_splits=3,
    )

    assert result["method"] == "Doubly Robust DML"
    assert result["effect_type"] == "ATE"
    assert math.isfinite(result["estimate"])
    assert isinstance(result["cate"], np.ndarray)
    assert result["cate"].shape == (160,)
    assert np.isfinite(result["cate"]).all()

    diagnostics = result["diagnostics"]
    assert diagnostics["n_obs"] == 160
    assert diagnostics["n_covariates"] == 100
    assert diagnostics["n_splits"] == 3
    assert diagnostics["n_repeats"] == 3
    assert diagnostics["normalize_ipw"] is True
    assert len(diagnostics["repeat_estimates"]) == 3
    assert diagnostics["nuisance_strategy"] == "validation_selected_gradient_boosting"
    assert set(diagnostics["selected_nuisance_profiles"]) == {"mu1", "mu0", "propensity"}
    assert "mu1_validation_rmse_mean" in diagnostics
    assert "mu0_validation_rmse_mean" in diagnostics
    assert "propensity_validation_log_loss_mean" in diagnostics
    assert math.isfinite(diagnostics["treated_weight_mean"])
    assert math.isfinite(diagnostics["control_weight_mean"])
    assert 0.02 <= diagnostics["propensity_min"] <= diagnostics["propensity_max"] <= 0.98
    assert math.isfinite(diagnostics["standard_error"])


def test_dr_dml_accepts_large_simulation_seed() -> None:
    simulated = generate_dataset(n=140, seed=10_020_300_510)

    result = estimate_dr_dml(
        simulated.frame,
        simulated.covariate_columns,
        seed=10_020_300_510,
        n_splits=4,
    )

    assert math.isfinite(result["estimate"])
    assert isinstance(result["diagnostics"], dict)
    assert result["diagnostics"]["n_splits"] >= 2


def test_dr_dml_can_override_repeat_count() -> None:
    simulated = generate_dataset(n=120, seed=20260520)

    result = estimate_dr_dml(
        simulated.frame,
        simulated.covariate_columns,
        seed=271_828,
        n_splits=3,
        n_repeats=1,
    )

    assert math.isfinite(result["estimate"])
    assert result["diagnostics"]["n_repeats"] == 1
    assert result["diagnostics"]["repeat_estimate_sd"] == 0.0
    assert len(result["diagnostics"]["repeat_estimates"]) == 1


def test_dr_dml_can_disable_ipw_normalization() -> None:
    simulated = generate_dataset(n=120, seed=20260522)

    result = estimate_dr_dml(
        simulated.frame,
        simulated.covariate_columns,
        seed=141_421,
        n_splits=3,
        n_repeats=1,
        normalize_ipw=False,
    )

    assert math.isfinite(result["estimate"])
    assert result["diagnostics"]["normalize_ipw"] is False


def test_dr_dml_reports_finite_tuning_losses_when_sample_is_large_enough() -> None:
    simulated = generate_dataset(n=360, seed=20260521)

    result = estimate_dr_dml(
        simulated.frame,
        simulated.covariate_columns,
        seed=314_159,
        n_splits=3,
        n_repeats=1,
    )

    diagnostics = result["diagnostics"]
    assert math.isfinite(result["estimate"])
    assert math.isfinite(diagnostics["mu1_validation_rmse_mean"])
    assert math.isfinite(diagnostics["mu0_validation_rmse_mean"])
    assert math.isfinite(diagnostics["propensity_validation_log_loss_mean"])
