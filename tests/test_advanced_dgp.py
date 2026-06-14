from __future__ import annotations

import numpy as np
import pandas as pd

from dml_vs_ps_sim.advanced_dgp import (
    COVARIATE_COLUMNS,
    ROLE_MAPPING,
    SCENARIOS,
    TRUTH_COLUMNS,
    generate_advanced_dataset,
)


def test_advanced_dataset_columns_and_roles() -> None:
    simulated = generate_advanced_dataset(n=75, seed=123, scenario="linear_constant")

    assert simulated.scenario == "linear_constant"
    assert simulated.treatment_column == "A"
    assert simulated.outcome_column == "Y"
    assert len(simulated.covariate_columns) == 100
    assert simulated.covariate_columns == COVARIATE_COLUMNS
    assert simulated.frame.loc[:, simulated.covariate_columns].shape == (75, 100)
    assert {"A", "Y", *TRUTH_COLUMNS}.issubset(simulated.frame.columns)

    assert set(simulated.role_mapping) == set(ROLE_MAPPING)
    assert {role: len(cols) for role, cols in simulated.role_mapping.items()} == {
        "confounders": 8,
        "treatment_only": 6,
        "outcome_only": 6,
        "effect_modifiers": 6,
        "instruments": 4,
        "noise": 70,
    }

    role_columns = [
        column for columns in simulated.role_mapping.values() for column in columns
    ]
    assert len(role_columns) == len(set(role_columns)) == 100
    assert role_columns == simulated.covariate_columns


def test_all_requested_scenarios_generate_valid_truth_columns() -> None:
    for scenario in SCENARIOS:
        simulated = generate_advanced_dataset(n=40, seed=456, scenario=scenario)
        frame = simulated.frame

        assert simulated.scenario == scenario
        assert set(frame["A"].unique()).issubset({0, 1})
        assert np.isfinite(frame["Y"]).all()
        assert frame["true_propensity"].between(0.0, 1.0).all()
        np.testing.assert_allclose(frame["true_mu1"] - frame["true_mu0"], frame["true_tau"])
        np.testing.assert_allclose(frame["true_tau"], frame["true_cate"])
        assert np.isclose(simulated.true_ate, frame["true_tau"].mean())


def test_null_effect_has_zero_true_effects() -> None:
    simulated = generate_advanced_dataset(n=80, seed=789, scenario="null_effect")
    frame = simulated.frame

    assert simulated.true_ate == 0.0
    np.testing.assert_allclose(frame["true_tau"], 0.0)
    np.testing.assert_allclose(frame["true_cate"], 0.0)
    np.testing.assert_allclose(frame["true_mu1"], frame["true_mu0"])


def test_heterogeneous_scenario_has_nonconstant_cate() -> None:
    simulated = generate_advanced_dataset(n=120, seed=101112, scenario="heterogeneous")
    frame = simulated.frame

    assert np.isclose(simulated.true_ate, 2.0)
    assert frame["true_tau"].std() > 0.25
    assert not np.allclose(frame["true_tau"], frame["true_tau"].iloc[0])
    np.testing.assert_allclose(frame["true_mu1"] - frame["true_mu0"], frame["true_cate"])


def test_advanced_dataset_is_deterministic_for_same_seed() -> None:
    first = generate_advanced_dataset(n=60, seed=131415, scenario="poor_overlap")
    second = generate_advanced_dataset(n=60, seed=131415, scenario="poor_overlap")
    different = generate_advanced_dataset(n=60, seed=131416, scenario="poor_overlap")

    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert first.true_ate == second.true_ate
    assert first.role_mapping == second.role_mapping
    assert not first.frame.equals(different.frame)
