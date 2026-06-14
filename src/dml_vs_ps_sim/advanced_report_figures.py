from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from dml_vs_ps_sim.advanced_dgp import ROLE_MAPPING


PALETTE = {
    "ink": "#1f2937",
    "muted": "#6b7280",
    "grid": "#e5e7eb",
    "blue": "#2563eb",
    "green": "#059669",
    "orange": "#d97706",
    "red": "#dc2626",
    "violet": "#7c3aed",
    "teal": "#0f766e",
    "slate": "#475569",
}

METHOD_COLORS = {
    "Doubly Robust DML": PALETTE["blue"],
    "Augmented IPTW": PALETTE["orange"],
    "Regular DML": PALETTE["green"],
    "BART causal model": PALETTE["violet"],
    "DML gradient boosting": PALETTE["blue"],
    "IPTW gradient boosting": PALETTE["orange"],
    "PS matching gradient boosting": PALETTE["teal"],
    "Naive linear regression": PALETTE["red"],
    "Covariate-adjusted linear regression": PALETTE["slate"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create figures for the advanced reports.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--advanced-summary", type=Path, default=Path("advanced_outputs_smoke/advanced_summary.csv"))
    parser.add_argument("--baseline-summary", type=Path, default=Path("outputs/summary.csv"))
    return parser.parse_args()


def save_all_figures(output_dir: Path, advanced_summary: Path, baseline_summary: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = [
        plot_architecture(output_dir),
        plot_covariate_roles(output_dir),
    ]
    if advanced_summary.exists():
        figure_paths.append(plot_advanced_performance(pd.read_csv(advanced_summary), output_dir))
    if baseline_summary.exists():
        figure_paths.append(plot_baseline_performance(pd.read_csv(baseline_summary), output_dir))
    return figure_paths


def plot_architecture(output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    nodes = [
        ("Data Agent", "DGP + truth\nroles + CATE", 0.12, 0.56, PALETTE["teal"]),
        ("DR-DML", "orthogonal AIPW\nrepeated cross-fit", 0.37, 0.78, PALETTE["blue"]),
        ("AIPTW", "outcome + PS\naugmentation", 0.37, 0.58, PALETTE["orange"]),
        ("Regular DML", "residualized\npartial linear", 0.37, 0.38, PALETTE["green"]),
        ("BART Adapter", "tree ensemble\nCATE surface", 0.37, 0.18, PALETTE["violet"]),
        ("Evaluation", "ATE bias + RMSE\nCATE MAE + discovery", 0.68, 0.56, PALETTE["slate"]),
        ("Markdown Report", "tables + figures\nrecommendations", 0.86, 0.56, PALETTE["red"]),
    ]

    for title, subtitle, x, y, color in nodes:
        _draw_node(ax, x, y, title, subtitle, color)

    for y in [0.78, 0.58, 0.38, 0.18]:
        _draw_arrow(ax, 0.22, 0.56, 0.28, y)
        _draw_arrow(ax, 0.48, y, 0.59, 0.56)
    _draw_arrow(ax, 0.77, 0.56, 0.78, 0.56)

    ax.text(
        0.5,
        0.95,
        "Advanced Causal Inference Simulation: Multi-Agent Flow",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        0.5,
        0.91,
        "Each method agent reads the same simulated truth and writes standardized effect/discovery outputs.",
        ha="center",
        va="center",
        fontsize=10.5,
        color=PALETTE["muted"],
    )

    path = output_dir / "advanced_multi_agent_architecture.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def _draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    title: str,
    subtitle: str,
    color: str,
) -> None:
    box = patches.FancyBboxPatch(
        (x - 0.09, y - 0.055),
        0.18,
        0.11,
        boxstyle="round,pad=0.018,rounding_size=0.018",
        linewidth=1.7,
        edgecolor=color,
        facecolor="#ffffff",
    )
    ax.add_patch(box)
    ax.text(x, y + 0.022, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=color)
    ax.text(x, y - 0.022, subtitle, ha="center", va="center", fontsize=8.8, color=PALETTE["ink"])


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    arrow = patches.FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.35,
        color="#94a3b8",
        connectionstyle="arc3,rad=0.08",
    )
    ax.add_patch(arrow)


def plot_covariate_roles(output_dir: Path) -> Path:
    roles = pd.DataFrame(
        {
            "role": [role.replace("_", " ").title() for role in ROLE_MAPPING],
            "count": [len(columns) for columns in ROLE_MAPPING.values()],
        }
    )
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["violet"], PALETTE["red"], "#94a3b8"]

    fig, (ax_bar, ax_donut) = plt.subplots(
        1,
        2,
        figsize=(13, 6.5),
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    sns.barplot(data=roles, y="role", x="count", ax=ax_bar, palette=colors, hue="role", legend=False)
    ax_bar.set_title("Known Covariate Roles", fontsize=14, fontweight="bold", color=PALETTE["ink"])
    ax_bar.set_xlabel("Variables")
    ax_bar.set_ylabel("")
    ax_bar.grid(axis="x", color=PALETTE["grid"])
    for container in ax_bar.containers:
        ax_bar.bar_label(container, padding=4, fontsize=9)

    wedges, _ = ax_donut.pie(
        roles["count"],
        colors=colors,
        startangle=90,
        wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2},
    )
    ax_donut.text(0, 0.05, "100", ha="center", va="center", fontsize=24, fontweight="bold", color=PALETTE["ink"])
    ax_donut.text(0, -0.12, "covariates", ha="center", va="center", fontsize=10, color=PALETTE["muted"])
    ax_donut.set_title("Signal vs Noise Composition", fontsize=14, fontweight="bold", color=PALETTE["ink"])
    ax_donut.legend(wedges, roles["role"], loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)

    fig.suptitle("Advanced DGP: Truth Labels for Relation Discovery", fontsize=17, fontweight="bold", color=PALETTE["ink"])
    fig.tight_layout()
    path = output_dir / "advanced_covariate_roles.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_advanced_performance(summary: pd.DataFrame, output_dir: Path) -> Path:
    summary = summary.copy()
    summary["abs_bias"] = summary["bias"].abs()
    method_order = (
        summary.groupby("method")["rmse"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    colors = [METHOD_COLORS.get(method, PALETTE["slate"]) for method in method_order]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    metrics = [
        ("rmse", "RMSE"),
        ("abs_bias", "Absolute Bias"),
        ("mean_cate_mae", "CATE MAE"),
    ]
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        sns.barplot(
            data=summary,
            y="method",
            x=metric,
            order=method_order,
            hue="method",
            palette=dict(zip(method_order, colors, strict=True)),
            legend=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=13.5, fontweight="bold", color=PALETTE["ink"])
        ax.set_xlabel("Lower is better")
        ax.set_ylabel("")
        ax.grid(axis="x", color=PALETTE["grid"])

    scenario_label = ", ".join(str(s) for s in sorted(summary["scenario"].unique()))
    n_label = ", ".join(str(n) for n in sorted(summary["n"].unique()))
    fig.suptitle("Advanced Pilot Performance Dashboard", fontsize=17, fontweight="bold", color=PALETTE["ink"])
    fig.text(
        0.5,
        0.935,
        f"Current available pilot data: scenarios={scenario_label}; n={n_label}. Use full study outputs for final inference.",
        ha="center",
        fontsize=9.5,
        color=PALETTE["muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = output_dir / "advanced_pilot_performance_dashboard.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_baseline_performance(summary: pd.DataFrame, output_dir: Path) -> Path:
    summary = summary.copy()
    summary["n_label"] = summary["n"].astype(str)
    method_order = (
        summary.groupby("method")["rmse"]
        .mean()
        .sort_values()
        .index.tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.lineplot(
        data=summary,
        x="n_label",
        y="rmse",
        hue="method",
        hue_order=method_order,
        palette=METHOD_COLORS,
        marker="o",
        linewidth=2.4,
        ax=axes[0],
    )
    axes[0].set_title("ATE RMSE Across Sample Sizes", fontsize=13.5, fontweight="bold", color=PALETTE["ink"])
    axes[0].set_xlabel("Sample size")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(color=PALETTE["grid"])

    sns.lineplot(
        data=summary,
        x="n_label",
        y="bias",
        hue="method",
        hue_order=method_order,
        palette=METHOD_COLORS,
        marker="o",
        linewidth=2.4,
        legend=False,
        ax=axes[1],
    )
    axes[1].axhline(0, color=PALETTE["ink"], linewidth=1.2, linestyle="--")
    axes[1].set_title("ATE Bias Across Sample Sizes", fontsize=13.5, fontweight="bold", color=PALETTE["ink"])
    axes[1].set_xlabel("Sample size")
    axes[1].set_ylabel("Bias")
    axes[1].grid(color=PALETTE["grid"])

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend_.remove()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Completed Baseline Simulation Results", fontsize=17, fontweight="bold", color=PALETTE["ink"])
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    path = output_dir / "baseline_full_simulation_performance.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    paths = save_all_figures(args.output_dir, args.advanced_summary, args.baseline_summary)
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
