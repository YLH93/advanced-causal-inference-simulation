from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dml_vs_ps_sim.advanced_dgp import generate_advanced_dataset
from dml_vs_ps_sim.advanced_methods import ADVANCED_ESTIMATORS


ADVANCED_RESULT_COLUMNS = [
    "scenario",
    "n",
    "rep",
    "method",
    "effect_type",
    "estimate",
    "true_effect",
    "bias",
    "cate_mae",
    "seed",
    "diagnostics",
]


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _cate_mae(result: dict[str, Any], frame: pd.DataFrame) -> float:
    cate = result.get("cate")
    if cate is None or "true_tau" not in frame:
        return float("nan")

    cate_array = np.asarray(cate, dtype=float)
    true_tau = frame["true_tau"].to_numpy(dtype=float)
    if cate_array.shape != true_tau.shape:
        return float("nan")
    return float(np.mean(np.abs(cate_array - true_tau)))


def run_one_advanced_replication(
    scenario: str,
    n: int,
    rep: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    seed = base_seed + n * 1_000_003 + rep
    simulated = generate_advanced_dataset(n=n, seed=seed, scenario=scenario)

    rows: list[dict[str, Any]] = []
    for offset, (method_name, estimator) in enumerate(ADVANCED_ESTIMATORS.items()):
        result = estimator(simulated.frame, simulated.covariate_columns, seed + offset * 10_000)
        estimate = float(result["estimate"])
        effect_type = str(result.get("effect_type", "ATE"))
        true_effect = float(simulated.true_ate)
        rows.append(
            {
                "scenario": scenario,
                "n": n,
                "rep": rep,
                "method": str(result.get("method", method_name)),
                "effect_type": effect_type,
                "estimate": estimate,
                "true_effect": true_effect,
                "bias": estimate - true_effect,
                "cate_mae": _cate_mae(result, simulated.frame),
                "seed": seed,
                "diagnostics": _json_dumps(result.get("diagnostics", {})),
            }
        )
    return rows


def _read_completed_reps(path: Path) -> set[int]:
    if not path.exists():
        return set()
    existing = pd.read_csv(path, usecols=["rep"])
    return set(existing["rep"].astype(int).unique())


def _append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows, columns=ADVANCED_RESULT_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_advanced_simulation(
    scenarios: list[str],
    n_values: list[int],
    reps: int,
    output_dir: Path,
    jobs: int,
    base_seed: int = 20260513,
    batch_size: int = 25,
    overwrite: bool = False,
) -> pd.DataFrame:
    checkpoint_dir = output_dir / "advanced_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for scenario in scenarios:
        for n in n_values:
            checkpoint_path = checkpoint_dir / f"raw_{scenario}_n{n}.csv"
            if overwrite and checkpoint_path.exists():
                checkpoint_path.unlink()

            completed_reps = _read_completed_reps(checkpoint_path)
            pending_reps = [rep for rep in range(reps) if rep not in completed_reps]
            print(
                f"scenario={scenario}, n={n}: "
                f"{len(completed_reps)} completed, {len(pending_reps)} pending"
            )

            for start in range(0, len(pending_reps), batch_size):
                batch_reps = pending_reps[start : start + batch_size]
                batch_results = Parallel(n_jobs=jobs, prefer="processes")(
                    delayed(run_one_advanced_replication)(
                        scenario=scenario, n=n, rep=rep, base_seed=base_seed
                    )
                    for rep in batch_reps
                )
                rows = [row for replication_rows in batch_results for row in replication_rows]
                _append_rows(checkpoint_path, rows)
                completed_total = len(completed_reps) + min(
                    start + batch_size, len(pending_reps)
                )
                print(
                    f"scenario={scenario}, n={n}: "
                    f"wrote batch through {completed_total}/{reps}"
                )

    checkpoint_paths = [
        checkpoint_dir / f"raw_{scenario}_n{n}.csv"
        for scenario in scenarios
        for n in n_values
    ]
    frames = [
        pd.read_csv(path)
        for path in checkpoint_paths
        if path.exists() and path.stat().st_size > 0
    ]
    if not frames:
        return pd.DataFrame(columns=ADVANCED_RESULT_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["scenario", "n", "rep", "method"]).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "advanced_raw_estimates.csv", index=False)
    return combined


def summarize_advanced_results(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.groupby(["scenario", "n", "method", "effect_type"], sort=False)
    summary = grouped.agg(
        repetitions=("estimate", "count"),
        mean_estimate=("estimate", "mean"),
        bias=("bias", "mean"),
        absolute_bias=("bias", lambda x: float(np.mean(np.abs(x)))),
        rmse=("bias", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        sd=("estimate", "std"),
        mean_cate_mae=("cate_mae", "mean"),
    ).reset_index()
    summary["monte_carlo_se"] = summary["sd"] / np.sqrt(summary["repetitions"])
    return summary.sort_values(["scenario", "n", "rmse", "method"]).reset_index(drop=True)

