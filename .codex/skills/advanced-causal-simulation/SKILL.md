---
name: advanced-causal-simulation
description: Run, extend, validate, and report this repository's advanced causal inference simulations. Use when working on DML, doubly robust DML, AIPTW, BART causal model adapters, causal simulation DGPs, effect-estimation metrics, relation-discovery metrics, report figures, or Markdown/notebook outputs in this repo.
---

# Advanced Causal Simulation

## Core Workflow

1. Read `AGENTS.md` at the repo root for project setup, commands, and guardrails.
2. Read `references/project-map.md` when locating modules, reports, or agent files.
3. Read `references/workflows.md` when running a smoke study, full study, figure generation, or report update.
4. Prefer the advanced estimator registry in `dml_vs_ps_sim.advanced_methods` instead of importing method files ad hoc.
5. Treat `BEST_DML_ESTIMATOR` as the default DML candidate unless the user explicitly asks for the regular partially linear DML baseline.

## Common Tasks

### Run a quick advanced smoke study

Use the script:

```powershell
.codex\skills\advanced-causal-simulation\scripts\run_advanced_smoke.ps1
```

Or run directly:

```powershell
uv run python -m dml_vs_ps_sim.advanced_run --reps 2 --n-values 120 --scenarios linear_constant heterogeneous --jobs 1 --output-dir advanced_outputs_smoke --batch-size 1 --overwrite
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs_smoke/advanced_raw_estimates.csv --output advanced_outputs_smoke/advanced_summary.csv
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
```

### Use the best DML estimator

```python
from dml_vs_ps_sim.advanced_dgp import generate_advanced_dataset
from dml_vs_ps_sim.advanced_methods import BEST_DML_ESTIMATOR

data = generate_advanced_dataset(n=1000, seed=123, scenario="heterogeneous")
result = BEST_DML_ESTIMATOR(data.frame, data.covariate_columns, seed=456)
```

### Update reports

Regenerate figures before editing report links:

```powershell
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
```

Then update:

- `advanced_causal_inference_simulation.md`
- `advanced_multi_agent_causal_simulation.md`
- `advanced_dml_design.md`

## Validation

After code changes, run:

```powershell
uv run pytest
```

If Windows temp/cache access is restricted, use the workspace-local environment variables described in `README.md`.

