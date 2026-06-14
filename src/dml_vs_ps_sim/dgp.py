from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dml_vs_ps_sim import TRUE_ATE


SIGNAL_COLUMNS = ["B1", "B2", "X1", "X2", "X3", "X4"]
NOISE_COLUMNS = [f"N{i:02d}" for i in range(1, 95)]
COVARIATE_COLUMNS = SIGNAL_COLUMNS + NOISE_COLUMNS


@dataclass(frozen=True)
class SimulatedData:
    """Container for one simulated dataset."""

    frame: pd.DataFrame
    true_ate: float
    covariate_columns: list[str]
    treatment_column: str = "A"
    outcome_column: str = "Y"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_dataset(n: int, seed: int, tau: float = TRUE_ATE) -> SimulatedData:
    """Generate one dataset with nonlinear confounding and a constant ATE."""

    rng = np.random.default_rng(seed)

    b1 = rng.binomial(1, 0.5, size=n)
    b2 = rng.binomial(1, 0.45, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    x3 = rng.normal(0.0, 1.0, size=n)
    x4 = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=(n, len(NOISE_COLUMNS)))

    propensity_linear_predictor = (
        -0.15
        + 0.65 * b1
        - 0.55 * b2
        + 0.45 * x1
        - 0.35 * x2
        + 0.55 * np.sin(x3)
        - 0.45 * (x4**2 - 1.0)
        + 0.35 * b1 * x3
        - 0.30 * b2 * np.cos(x4)
    )
    true_propensity = np.clip(sigmoid(propensity_linear_predictor), 0.05, 0.95)
    treatment = rng.binomial(1, true_propensity)

    baseline_outcome = (
        1.0
        + 1.00 * x1
        - 0.85 * x2
        + 1.10 * np.sin(x3)
        + 0.65 * (x4**2 - 1.0)
        + 0.80 * b1
        + 0.70 * b2 * np.cos(x3)
        + 0.70 * x3 * b1
        - 0.60 * x4 * b2
    )
    outcome = baseline_outcome + tau * treatment + rng.normal(0.0, 1.0, size=n)

    data = pd.DataFrame(
        {
            "B1": b1,
            "B2": b2,
            "X1": x1,
            "X2": x2,
            "X3": x3,
            "X4": x4,
            "A": treatment,
            "Y": outcome,
            "true_propensity": true_propensity,
        }
    )
    noise_frame = pd.DataFrame(noise, columns=NOISE_COLUMNS)
    data = pd.concat([data, noise_frame], axis=1)

    ordered_columns = COVARIATE_COLUMNS + ["A", "Y", "true_propensity"]
    return SimulatedData(
        frame=data.loc[:, ordered_columns],
        true_ate=tau,
        covariate_columns=COVARIATE_COLUMNS.copy(),
    )

