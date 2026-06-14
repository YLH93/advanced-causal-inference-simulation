from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot DML vs propensity score simulation results.")
    parser.add_argument("--input", type=Path, default=Path("outputs/raw_estimates.csv"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/summary.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/plots"))
    return parser.parse_args()


def plot_ate(results: pd.DataFrame, output_dir: Path) -> Path:
    true_ate = float(results["true_ate"].iloc[0])
    plt.figure(figsize=(12, 7))
    sns.pointplot(
        data=results,
        x="n",
        y="estimate",
        hue="method",
        errorbar=("ci", 95),
        dodge=0.45,
    )
    plt.axhline(true_ate, color="black", linestyle="--", linewidth=1.2, label="True ATE")
    plt.title("ATE Estimates by Method and Sample Size")
    plt.xlabel("Sample size")
    plt.ylabel("Estimated ATE")
    plt.legend(loc="best", fontsize="small")
    plt.tight_layout()
    path = output_dir / "ate_comparison.png"
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def plot_bias(summary: pd.DataFrame, output_dir: Path) -> Path:
    plt.figure(figsize=(12, 7))
    sns.barplot(data=summary, x="n", y="bias", hue="method")
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    plt.title("Bias by Method and Sample Size")
    plt.xlabel("Sample size")
    plt.ylabel("Mean bias")
    plt.legend(loc="best", fontsize="small")
    plt.tight_layout()
    path = output_dir / "bias_comparison.png"
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def main() -> None:
    args = parse_args()
    results = pd.read_csv(args.input)
    summary = pd.read_csv(args.summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ate_path = plot_ate(results, args.output_dir)
    bias_path = plot_bias(summary, args.output_dir)
    print(f"Wrote {ate_path}")
    print(f"Wrote {bias_path}")


if __name__ == "__main__":
    main()

