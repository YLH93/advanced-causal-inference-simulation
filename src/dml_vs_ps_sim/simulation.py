from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dml_vs_ps_sim.dgp import generate_dataset
from dml_vs_ps_sim.estimators import estimate_all


RESULT_COLUMNS = [
    "n",
    "rep",
    "method",
    "estimate",
    "true_ate",
    "bias",
    "seed",
]


def run_one_replication(n: int, rep: int, base_seed: int) -> list[dict[str, float | int | str]]:
    seed = base_seed + n * 1_000_003 + rep
    simulated = generate_dataset(n=n, seed=seed)
    estimates = estimate_all(simulated.frame, simulated.covariate_columns, seed=seed)

    rows: list[dict[str, float | int | str]] = []
    for method, estimate in estimates.items():
        rows.append(
            {
                "n": n,
                "rep": rep,
                "method": method,
                "estimate": estimate,
                "true_ate": simulated.true_ate,
                "bias": estimate - simulated.true_ate,
                "seed": seed,
            }
        )
    return rows


def _read_completed_reps(path: Path) -> set[int]:
    if not path.exists():
        return set()
    existing = pd.read_csv(path, usecols=["rep"])
    return set(existing["rep"].astype(int).unique())


def _append_rows(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    frame = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_simulation(
    n_values: list[int],
    reps: int,
    output_dir: Path,
    jobs: int,
    base_seed: int = 20260510,
    batch_size: int = 25,
    overwrite: bool = False,
) -> pd.DataFrame:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for n in n_values:
        checkpoint_path = checkpoint_dir / f"raw_estimates_n{n}.csv"
        if overwrite and checkpoint_path.exists():
            checkpoint_path.unlink()

        completed_reps = _read_completed_reps(checkpoint_path)
        pending_reps = [rep for rep in range(reps) if rep not in completed_reps]
        print(f"n={n}: {len(completed_reps)} completed, {len(pending_reps)} pending")

        for start in range(0, len(pending_reps), batch_size):
            batch_reps = pending_reps[start : start + batch_size]
            batch_results = Parallel(n_jobs=jobs, prefer="processes")(
                delayed(run_one_replication)(n=n, rep=rep, base_seed=base_seed)
                for rep in batch_reps
            )
            rows = [row for replication_rows in batch_results for row in replication_rows]
            _append_rows(checkpoint_path, rows)
            completed_total = len(completed_reps) + min(start + batch_size, len(pending_reps))
            print(f"n={n}: wrote batch through {completed_total}/{reps} replications")

    frames = [
        pd.read_csv(path)
        for path in [checkpoint_dir / f"raw_estimates_n{n}.csv" for n in n_values]
        if path.exists() and path.stat().st_size > 0
    ]
    if not frames:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["n", "rep", "method"]).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "raw_estimates.csv", index=False)
    return combined


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.groupby(["n", "method"], sort=False)
    summary = grouped.agg(
        repetitions=("estimate", "count"),
        mean_estimate=("estimate", "mean"),
        bias=("bias", "mean"),
        absolute_bias=("bias", lambda x: float(np.mean(np.abs(x)))),
        rmse=("bias", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        sd=("estimate", "std"),
    ).reset_index()
    summary["monte_carlo_se"] = summary["sd"] / np.sqrt(summary["repetitions"])
    return summary.sort_values(["n", "rmse", "method"]).reset_index(drop=True)
