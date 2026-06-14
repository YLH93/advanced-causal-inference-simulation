from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a notebook report for the simulation.")
    parser.add_argument("--raw", type=Path, default=Path("outputs/raw_estimates.csv"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/summary.csv"))
    parser.add_argument("--plot-dir", type=Path, default=Path("outputs/plots"))
    parser.add_argument("--output", type=Path, default=Path("DML_vs_PS_simulation_report.ipynb"))
    return parser.parse_args()


def markdown_cell(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def frame_to_markdown(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    rows = [[str(value) for value in row] for row in frame.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def format_summary_table(summary: pd.DataFrame) -> str:
    display_columns = [
        "n",
        "method",
        "mean_estimate",
        "bias",
        "absolute_bias",
        "rmse",
        "sd",
        "monte_carlo_se",
    ]
    table = summary.loc[:, display_columns].copy()
    numeric_columns = [col for col in display_columns if col not in {"n", "method"}]
    for col in numeric_columns:
        table[col] = table[col].map(lambda value: f"{value:.4f}")
    return frame_to_markdown(table)


def best_method_table(summary: pd.DataFrame) -> str:
    best = summary.sort_values(["n", "rmse"]).groupby("n", as_index=False).first()
    best = best.loc[:, ["n", "method", "bias", "rmse", "mean_estimate"]].copy()
    for col in ["bias", "rmse", "mean_estimate"]:
        best[col] = best[col].map(lambda value: f"{value:.4f}")
    return frame_to_markdown(best)


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(args.raw)
    summary = pd.read_csv(args.summary)

    methods = sorted(raw["method"].unique())
    n_values = sorted(raw["n"].unique())
    repetitions = raw.groupby("n")["rep"].nunique().to_dict()
    total_rows = len(raw)
    best_table = best_method_table(summary)
    summary_table = format_summary_table(summary.sort_values(["n", "rmse", "method"]))

    dml_rows = summary[summary["method"] == "DML gradient boosting"].sort_values("n")
    dml_sentence = "; ".join(
        f"n={int(row.n)} bias={row.bias:.4f}, RMSE={row.rmse:.4f}"
        for row in dml_rows.itertuples(index=False)
    )

    notebook = {
        "cells": [
            markdown_cell(
                "# Double Machine Learning vs Propensity Score Methods\n\n"
                "This notebook reports the full Monte Carlo simulation comparing ATE estimators "
                "for a continuous outcome with nonlinear confounding and 100 covariates."
            ),
            markdown_cell(
                "## Simulation Design\n\n"
                f"- Sample sizes: {', '.join(str(n) for n in n_values)}\n"
                f"- Repetitions per sample size: {', '.join(f'n={n}: {repetitions[n]}' for n in n_values)}\n"
                f"- Total estimate rows: {total_rows:,}\n"
                "- True ATE: 2.0\n"
                "- Covariates: 94 noise variables, 2 binary signal variables, and 4 continuous signal variables\n"
                "- Treatment assignment: nonlinear gradient-boosting-relevant propensity structure with overlap clipping\n"
                "- Outcome: continuous, with linear terms, nonlinear terms, and binary-continuous interactions\n\n"
                "Methods compared:\n\n"
                + "\n".join(f"- {method}" for method in methods)
            ),
            code_cell(
                "from pathlib import Path\n"
                "import pandas as pd\n"
                "import matplotlib.pyplot as plt\n\n"
                "raw = pd.read_csv('outputs/raw_estimates.csv')\n"
                "summary = pd.read_csv('outputs/summary.csv')\n"
                "summary.sort_values(['n', 'rmse', 'method'])"
            ),
            markdown_cell(
                "## Main Findings\n\n"
                "Double machine learning had the lowest RMSE at every sample size in this simulation. "
                f"For DML specifically: {dml_sentence}.\n\n"
                "The naive regression remained strongly upward biased because it ignored confounding. "
                "The linearly adjusted regression reduced some confounding but stayed biased because the "
                "true outcome surface contains nonlinear and interaction terms. IPTW retained upward bias "
                "under the estimated propensity model, while propensity score matching was unstable at "
                "n=100 and still biased at larger n in this design."
            ),
            markdown_cell("## Best Method by RMSE\n\n" + best_table),
            markdown_cell("## Full Summary Table\n\n" + summary_table),
            markdown_cell(
                "## ATE Estimates\n\n"
                "The dashed reference line marks the true ATE of 2.0.\n\n"
                "![ATE comparison](outputs/plots/ate_comparison.png)"
            ),
            markdown_cell(
                "## Bias Comparison\n\n"
                "Values closer to zero indicate less average bias across the 1000 replications.\n\n"
                "![Bias comparison](outputs/plots/bias_comparison.png)"
            ),
            code_cell(
                "# Optional: inspect raw Monte Carlo estimates\n"
                "raw.head()"
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    args.output.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
