# Agent Guide

This repository contains reproducible simulations for comparing causal inference methods, with special focus on double machine learning and advanced doubly robust estimators.

## Setup

Use `uv`:

```powershell
uv sync --dev
```

If the default cache or temp folders are blocked on Windows, set workspace-local paths:

```powershell
New-Item -ItemType Directory -Force -Path .tmp
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
```

## Key Commands

Run tests:

```powershell
uv run pytest
```

Run the advanced smoke study:

```powershell
uv run python -m dml_vs_ps_sim.advanced_run --reps 2 --n-values 120 --scenarios linear_constant heterogeneous --jobs 1 --output-dir advanced_outputs_smoke --batch-size 1 --overwrite
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs_smoke/advanced_raw_estimates.csv --output advanced_outputs_smoke/advanced_summary.csv
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
```

Run the baseline full study:

```powershell
uv run python -m dml_vs_ps_sim.run --reps 1000 --n-values 100 1000 10000 --jobs -1
uv run python -m dml_vs_ps_sim.summarize
uv run python -m dml_vs_ps_sim.plot
```

## Architecture

- Advanced DGP: `src/dml_vs_ps_sim/advanced_dgp.py`
- Advanced method registry: `src/dml_vs_ps_sim/advanced_methods/__init__.py`
- Best DML estimator: `BEST_DML_ESTIMATOR`, currently `estimate_dr_dml`
- Advanced runner: `src/dml_vs_ps_sim/advanced_run.py`
- Advanced summary: `src/dml_vs_ps_sim/advanced_summarize.py`
- Report figures: `src/dml_vs_ps_sim/advanced_report_figures.py`

## Editing Rules

- Prefer existing package patterns and CLI modules.
- Keep output directories resumable and ignored.
- Do not count single-arm treatment samples as valid causal estimates.
- Keep `Doubly Robust DML` as the default best DML candidate unless the user asks otherwise.
- After estimator changes, run focused tests plus the full suite.

