from __future__ import annotations

import math
import importlib.util
from pathlib import Path

import numpy as np

from dml_vs_ps_sim.dgp import generate_dataset


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "dml_vs_ps_sim"
    / "advanced_methods"
    / "aiptw.py"
)
SPEC = importlib.util.spec_from_file_location("aiptw_under_test", MODULE_PATH)
assert SPEC is not None
assert SPEC.loader is not None
aiptw_under_test = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aiptw_under_test)
estimate_aiptw = aiptw_under_test.estimate_aiptw


def test_aiptw_returns_expected_result_shape() -> None:
    simulated = generate_dataset(n=120, seed=20260513)

    result = estimate_aiptw(simulated.frame, simulated.covariate_columns, seed=17)

    assert result["method"] == "Augmented IPTW"
    assert result["effect_type"] == "ATE"
    assert math.isfinite(result["estimate"])
    assert isinstance(result["diagnostics"], dict)
    assert result["cate"].shape == (120,)
    assert np.all(np.isfinite(result["cate"]))


def test_aiptw_diagnostics_are_finite() -> None:
    simulated = generate_dataset(n=160, seed=20260514)

    result = estimate_aiptw(simulated.frame, simulated.covariate_columns, seed=99)
    diagnostics = result["diagnostics"]

    assert diagnostics["treated_count"] > 0
    assert diagnostics["control_count"] > 0
    assert 0.02 <= diagnostics["propensity_min"] <= diagnostics["propensity_max"] <= 0.98
    assert diagnostics["finite"] is True
    assert all(
        math.isfinite(value)
        for value in diagnostics.values()
        if isinstance(value, float)
    )
