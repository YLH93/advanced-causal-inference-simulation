# Repository Instructions for Coding Agents

This repository simulates causal effect estimation with baseline and advanced multi-agent causal inference workflows.

Before editing, read `AGENTS.md`.

## Preferred Commands

```powershell
uv sync --dev
uv run pytest
```

Advanced smoke workflow:

```powershell
uv run python -m dml_vs_ps_sim.advanced_run --reps 2 --n-values 120 --scenarios linear_constant heterogeneous --jobs 1 --output-dir advanced_outputs_smoke --batch-size 1 --overwrite
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs_smoke/advanced_raw_estimates.csv --output advanced_outputs_smoke/advanced_summary.csv
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
```

## Best DML

Use `dml_vs_ps_sim.advanced_methods.BEST_DML_ESTIMATOR` for the default best DML implementation. It currently points to repeated, tuned, doubly robust DML.

## Guardrails

- Return `NaN` for causal estimates when a sample lacks either treated or control units.
- Preserve checkpointed/resumable output behavior.
- Keep generated large outputs out of commits unless the user asks to publish them.
- Run tests after estimator or DGP changes.

