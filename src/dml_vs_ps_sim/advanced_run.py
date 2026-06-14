from __future__ import annotations

import argparse
from pathlib import Path

from dml_vs_ps_sim.advanced_simulation import run_advanced_simulation


DEFAULT_SCENARIOS = [
    "linear_constant",
    "nonlinear_constant",
    "heterogeneous",
    "poor_overlap",
    "null_effect",
    "instrument_heavy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the advanced causal simulation study.")
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--n-values", type=int, nargs="+", default=[250, 1000])
    parser.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--base-seed", type=int, default=20260513)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_advanced_simulation(
        scenarios=args.scenarios,
        n_values=args.n_values,
        reps=args.reps,
        output_dir=args.output_dir,
        jobs=args.jobs,
        base_seed=args.base_seed,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(results):,} rows to {args.output_dir / 'advanced_raw_estimates.csv'}")


if __name__ == "__main__":
    main()

