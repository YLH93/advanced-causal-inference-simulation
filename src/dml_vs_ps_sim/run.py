from __future__ import annotations

import argparse
from pathlib import Path

from dml_vs_ps_sim.simulation import run_simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DML vs propensity score simulation.")
    parser.add_argument("--reps", type=int, default=1000, help="Replications per sample size.")
    parser.add_argument(
        "--n-values",
        type=int,
        nargs="+",
        default=[100, 1000, 10000],
        help="Sample sizes to simulate.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=-1,
        help="Parallel jobs for joblib. Use -1 for all available cores.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--base-seed", type=int, default=20260510)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_simulation(
        n_values=args.n_values,
        reps=args.reps,
        output_dir=args.output_dir,
        jobs=args.jobs,
        base_seed=args.base_seed,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(results):,} rows to {args.output_dir / 'raw_estimates.csv'}")


if __name__ == "__main__":
    main()

