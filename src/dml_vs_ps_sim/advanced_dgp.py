from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


DEFAULT_ATE = 2.0

CONFOUNDER_COLUMNS = [f"C{i:02d}" for i in range(1, 9)]
TREATMENT_ONLY_COLUMNS = [f"T{i:02d}" for i in range(1, 7)]
OUTCOME_ONLY_COLUMNS = [f"O{i:02d}" for i in range(1, 7)]
EFFECT_MODIFIER_COLUMNS = [f"M{i:02d}" for i in range(1, 7)]
INSTRUMENT_COLUMNS = [f"Z{i:02d}" for i in range(1, 5)]
NOISE_COLUMNS = [f"N{i:03d}" for i in range(1, 71)]

ROLE_MAPPING = {
    "confounders": CONFOUNDER_COLUMNS,
    "treatment_only": TREATMENT_ONLY_COLUMNS,
    "outcome_only": OUTCOME_ONLY_COLUMNS,
    "effect_modifiers": EFFECT_MODIFIER_COLUMNS,
    "instruments": INSTRUMENT_COLUMNS,
    "noise": NOISE_COLUMNS,
}

ROLE_DESCRIPTIONS = {
    "confounders": "Affect both treatment assignment and the untreated outcome.",
    "treatment_only": "Affect treatment assignment but not the outcome.",
    "outcome_only": "Affect the untreated outcome but not treatment assignment.",
    "effect_modifiers": "Affect the conditional treatment effect tau(X).",
    "instruments": "Strongly affect treatment assignment but not the outcome.",
    "noise": "Affect neither treatment assignment nor outcome.",
}

COVARIATE_COLUMNS = [
    column for columns in ROLE_MAPPING.values() for column in columns
]
COVARIATE_ROLE_BY_COLUMN = {
    column: role for role, columns in ROLE_MAPPING.items() for column in columns
}

SCENARIOS = (
    "linear_constant",
    "nonlinear_constant",
    "heterogeneous",
    "poor_overlap",
    "null_effect",
    "instrument_heavy",
)

TRUTH_COLUMNS = [
    "true_propensity",
    "true_mu0",
    "true_mu1",
    "true_tau",
    "true_cate",
]


@dataclass(frozen=True)
class AdvancedSimulatedData:
    """Container for one advanced causal simulation dataset."""

    frame: pd.DataFrame
    true_ate: float
    covariate_columns: list[str]
    role_mapping: dict[str, list[str]]
    scenario: str
    treatment_column: str = "A"
    outcome_column: str = "Y"


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable enough sigmoid for moderate simulation logits."""

    return 1.0 / (1.0 + np.exp(-values))


def generate_advanced_dataset(
    n: int,
    seed: int,
    scenario: str = "heterogeneous",
    outcome_sd: float = 1.0,
) -> AdvancedSimulatedData:
    """Generate one advanced causal inference simulation dataset.

    The structural data-generating process is intentionally sparse: only the
    named role groups affect treatment, outcome, or treatment-effect
    heterogeneity. The remaining variables are pure noise and are included to
    stress high-dimensional relation discovery.
    """

    if n <= 0:
        raise ValueError("n must be positive.")
    if scenario not in SCENARIOS:
        valid = ", ".join(SCENARIOS)
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of: {valid}.")
    if outcome_sd < 0:
        raise ValueError("outcome_sd must be non-negative.")

    rng = np.random.default_rng(seed)
    covariates = _generate_covariates(n=n, rng=rng)

    treatment_score = _treatment_linear_predictor(covariates, scenario)
    clip_low, clip_high = (0.01, 0.99) if scenario == "poor_overlap" else (0.05, 0.95)
    true_propensity = np.clip(sigmoid(treatment_score), clip_low, clip_high)
    treatment = rng.binomial(1, true_propensity)

    true_mu0 = _baseline_outcome(covariates, scenario)
    true_tau = _treatment_effect(covariates, scenario)
    true_mu1 = true_mu0 + true_tau
    observed_mean = np.where(treatment == 1, true_mu1, true_mu0)
    outcome = observed_mean + rng.normal(0.0, outcome_sd, size=n)

    frame = covariates.copy()
    frame["A"] = treatment
    frame["Y"] = outcome
    frame["true_propensity"] = true_propensity
    frame["true_mu0"] = true_mu0
    frame["true_mu1"] = true_mu1
    frame["true_tau"] = true_tau
    frame["true_cate"] = true_tau

    ordered_columns = COVARIATE_COLUMNS + ["A", "Y"] + TRUTH_COLUMNS
    return AdvancedSimulatedData(
        frame=frame.loc[:, ordered_columns],
        true_ate=float(np.mean(true_tau)),
        covariate_columns=COVARIATE_COLUMNS.copy(),
        role_mapping=_copy_role_mapping(),
        scenario=scenario,
    )


def _copy_role_mapping() -> dict[str, list[str]]:
    return {role: columns.copy() for role, columns in ROLE_MAPPING.items()}


def _generate_covariates(n: int, rng: np.random.Generator) -> pd.DataFrame:
    latent = rng.normal(size=(n, 5))
    covariates: dict[str, np.ndarray] = {}

    confounders = rng.normal(size=(n, len(CONFOUNDER_COLUMNS)))
    confounders[:, 0:4] += 0.45 * latent[:, [0]]
    confounders[:, 4:8] += 0.35 * latent[:, [1]]
    covariates["C01"] = confounders[:, 0]
    covariates["C02"] = confounders[:, 1]
    covariates["C03"] = _binary_from_score(rng, -0.15 + 0.75 * confounders[:, 2])
    covariates["C04"] = confounders[:, 3]
    covariates["C05"] = confounders[:, 4]
    covariates["C06"] = _binary_from_score(rng, 0.10 - 0.65 * confounders[:, 5])
    covariates["C07"] = confounders[:, 6]
    covariates["C08"] = confounders[:, 7]

    treatment_only = rng.normal(size=(n, len(TREATMENT_ONLY_COLUMNS)))
    treatment_only[:, 0:3] += 0.40 * latent[:, [2]]
    covariates["T01"] = treatment_only[:, 0]
    covariates["T02"] = treatment_only[:, 1]
    covariates["T03"] = _binary_from_score(rng, 0.25 + 0.60 * treatment_only[:, 2])
    covariates["T04"] = treatment_only[:, 3]
    covariates["T05"] = _binary_from_score(rng, -0.20 + 0.55 * treatment_only[:, 4])
    covariates["T06"] = treatment_only[:, 5]

    outcome_only = rng.normal(size=(n, len(OUTCOME_ONLY_COLUMNS)))
    outcome_only[:, 0:3] += 0.35 * latent[:, [3]]
    covariates["O01"] = outcome_only[:, 0]
    covariates["O02"] = outcome_only[:, 1]
    covariates["O03"] = _binary_from_score(rng, -0.05 + 0.70 * outcome_only[:, 2])
    covariates["O04"] = outcome_only[:, 3]
    covariates["O05"] = outcome_only[:, 4]
    covariates["O06"] = _binary_from_score(rng, 0.15 - 0.65 * outcome_only[:, 5])

    modifiers = rng.normal(size=(n, len(EFFECT_MODIFIER_COLUMNS)))
    modifiers[:, 0:4] += 0.30 * latent[:, [4]]
    covariates["M01"] = modifiers[:, 0]
    covariates["M02"] = _binary_from_score(rng, 0.05 + 0.70 * modifiers[:, 1])
    covariates["M03"] = modifiers[:, 2]
    covariates["M04"] = modifiers[:, 3]
    covariates["M05"] = modifiers[:, 4]
    covariates["M06"] = _binary_from_score(rng, -0.10 - 0.60 * modifiers[:, 5])

    instruments = rng.normal(size=(n, len(INSTRUMENT_COLUMNS)))
    covariates["Z01"] = instruments[:, 0]
    covariates["Z02"] = instruments[:, 1]
    covariates["Z03"] = _binary_from_score(rng, 0.15 + 0.75 * instruments[:, 2])
    covariates["Z04"] = _binary_from_score(rng, -0.10 - 0.65 * instruments[:, 3])

    noise = rng.normal(size=(n, len(NOISE_COLUMNS)))
    frame = pd.DataFrame(covariates)
    noise_frame = pd.DataFrame(noise, columns=NOISE_COLUMNS)
    return pd.concat([frame, noise_frame], axis=1).loc[:, COVARIATE_COLUMNS]


def _binary_from_score(
    rng: np.random.Generator,
    score: np.ndarray,
) -> np.ndarray:
    return rng.binomial(1, sigmoid(score)).astype(int)


def _treatment_linear_predictor(frame: pd.DataFrame, scenario: str) -> np.ndarray:
    c1, c2, c3, c4 = _cols(frame, "C01", "C02", "C03", "C04")
    c5, c6, c7, c8 = _cols(frame, "C05", "C06", "C07", "C08")
    t1, t2, t3, t4 = _cols(frame, "T01", "T02", "T03", "T04")
    t5, t6 = _cols(frame, "T05", "T06")
    z1, z2, z3, z4 = _cols(frame, "Z01", "Z02", "Z03", "Z04")

    score = (
        -0.10
        + 0.42 * c1
        - 0.36 * c2
        + 0.38 * c3
        - 0.30 * c4
        + 0.28 * c5
        - 0.24 * c6
        + 0.24 * c7
        - 0.18 * c8
        + 0.34 * t1
        - 0.30 * t2
        + 0.34 * t3
        + 0.22 * t4
        - 0.24 * t5
        + 0.18 * t6
    )

    if scenario != "linear_constant":
        score = score + (
            0.42 * np.sin(c5)
            - 0.34 * (c7**2 - 1.0)
            + 0.28 * c1 * c6
            - 0.25 * np.cos(t6)
            + 0.22 * t2 * t5
        )

    if scenario == "instrument_heavy":
        score = score + 1.70 * z1 - 1.45 * z2 + 1.30 * z3 - 1.15 * z4
    else:
        score = score + 0.40 * z1 - 0.34 * z2 + 0.36 * z3 - 0.28 * z4

    if scenario == "poor_overlap":
        score = 1.85 * score

    return score


def _baseline_outcome(frame: pd.DataFrame, scenario: str) -> np.ndarray:
    c1, c2, c3, c4 = _cols(frame, "C01", "C02", "C03", "C04")
    c5, c6, c7, c8 = _cols(frame, "C05", "C06", "C07", "C08")
    o1, o2, o3, o4 = _cols(frame, "O01", "O02", "O03", "O04")
    o5, o6 = _cols(frame, "O05", "O06")

    mu0 = (
        0.75
        + 0.72 * c1
        - 0.62 * c2
        + 0.55 * c3
        - 0.48 * c4
        + 0.42 * c5
        - 0.34 * c6
        + 0.31 * c7
        - 0.26 * c8
        + 0.64 * o1
        - 0.57 * o2
        + 0.52 * o3
        + 0.46 * o4
        - 0.36 * o5
        + 0.30 * o6
    )

    if scenario != "linear_constant":
        mu0 = mu0 + (
            0.72 * np.sin(c5)
            + 0.48 * (c7**2 - 1.0)
            - 0.42 * c1 * c6
            + 0.58 * np.cos(o4)
            - 0.44 * (o5**2 - 1.0)
            + 0.36 * o2 * o6
        )

    return mu0


def _treatment_effect(frame: pd.DataFrame, scenario: str) -> np.ndarray:
    n = len(frame)
    if scenario == "null_effect":
        return np.zeros(n)

    if scenario != "heterogeneous":
        return np.full(n, DEFAULT_ATE)

    m1, m2, m3, m4 = _cols(frame, "M01", "M02", "M03", "M04")
    m5, m6 = _cols(frame, "M05", "M06")
    c1 = frame["C01"].to_numpy()
    heterogeneity = (
        0.65 * m1
        - 0.50 * m2
        + 0.45 * np.sin(m3)
        + 0.32 * c1 * m4
        + 0.30 * (m5**2 - 1.0)
        - 0.42 * m6
    )
    heterogeneity = heterogeneity - np.mean(heterogeneity)
    return DEFAULT_ATE + heterogeneity


def _cols(frame: pd.DataFrame, *columns: str) -> tuple[np.ndarray, ...]:
    return tuple(frame[column].to_numpy() for column in columns)
