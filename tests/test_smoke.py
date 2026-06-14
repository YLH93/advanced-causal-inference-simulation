from __future__ import annotations

import math

import pandas as pd

from dml_vs_ps_sim import TRUE_ATE
from dml_vs_ps_sim.dgp import COVARIATE_COLUMNS, generate_dataset
from dml_vs_ps_sim.estimators import ESTIMATORS
from dml_vs_ps_sim.plot import plot_ate, plot_bias
from dml_vs_ps_sim.simulation import run_simulation, summarize_results


def test_generate_dataset_shape_and_true_ate() -> None:
    simulated = generate_dataset(n=100, seed=123)

    assert simulated.true_ate == TRUE_ATE
    assert len(simulated.covariate_columns) == 100
    assert simulated.covariate_columns == COVARIATE_COLUMNS
    assert simulated.frame.loc[:, simulated.covariate_columns].shape == (100, 100)
    assert {"A", "Y"}.issubset(simulated.frame.columns)


def test_each_estimator_returns_finite_value() -> None:
    simulated = generate_dataset(n=120, seed=456)

    for offset, (method, estimator) in enumerate(ESTIMATORS.items()):
        estimate = estimator(simulated.frame, simulated.covariate_columns, 789 + offset)
        assert math.isfinite(estimate), method


def test_estimators_accept_large_simulation_seeds() -> None:
    simulated = generate_dataset(n=120, seed=10_020_300_510)

    for offset, (method, estimator) in enumerate(ESTIMATORS.items()):
        estimate = estimator(simulated.frame, simulated.covariate_columns, 10_020_300_510 + offset)
        assert math.isfinite(estimate), method


def test_tiny_simulation_summary_and_plots(tmp_path) -> None:
    output_dir = tmp_path / "outputs"
    results = run_simulation(
        n_values=[100],
        reps=2,
        output_dir=output_dir,
        jobs=1,
        batch_size=1,
        overwrite=True,
    )

    assert len(results) == 2 * len(ESTIMATORS)
    assert (output_dir / "raw_estimates.csv").exists()

    summary = summarize_results(results)
    assert set(summary["method"]) == set(ESTIMATORS)
    assert {"mean_estimate", "bias", "absolute_bias", "rmse", "monte_carlo_se"}.issubset(
        summary.columns
    )

    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    assert pd.read_csv(summary_path).shape[0] == len(ESTIMATORS)

    plot_dir = output_dir / "plots"
    plot_dir.mkdir()
    ate_path = plot_ate(results, plot_dir)
    bias_path = plot_bias(summary, plot_dir)
    assert ate_path.exists()
    assert bias_path.exists()
