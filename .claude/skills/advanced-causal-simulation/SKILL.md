---
name: advanced-causal-simulation
description: Use for this repository's advanced causal inference simulations, including advanced DGPs, DR-DML, AIPTW, Regular DML, BART causal adapters, report figures, and Markdown reports.
---

# Advanced Causal Simulation

Read `AGENTS.md` first. For detailed paths and workflows, read:

- `.codex/skills/advanced-causal-simulation/references/project-map.md`
- `.codex/skills/advanced-causal-simulation/references/workflows.md`

Use `dml_vs_ps_sim.advanced_methods.BEST_DML_ESTIMATOR` as the default best DML estimator.

Run validation with:

```powershell
uv run pytest
```

Run a smoke study with:

```powershell
uv run python -m dml_vs_ps_sim.advanced_run --reps 2 --n-values 120 --scenarios linear_constant heterogeneous --jobs 1 --output-dir advanced_outputs_smoke --batch-size 1 --overwrite
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs_smoke/advanced_raw_estimates.csv --output advanced_outputs_smoke/advanced_summary.csv
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
```

