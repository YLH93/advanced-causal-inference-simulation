# Workflows

## Setup

```powershell
uv sync --dev
```

If the shell cannot access global `uv` cache or temp folders:

```powershell
New-Item -ItemType Directory -Force -Path .tmp
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
```

## Baseline Full Simulation

```powershell
uv run python -m dml_vs_ps_sim.run --reps 1000 --n-values 100 1000 10000 --jobs -1
uv run python -m dml_vs_ps_sim.summarize
uv run python -m dml_vs_ps_sim.plot
```

## Advanced Smoke Study

```powershell
uv run python -m dml_vs_ps_sim.advanced_run --reps 2 --n-values 120 --scenarios linear_constant heterogeneous --jobs 1 --output-dir advanced_outputs_smoke --batch-size 1 --overwrite
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs_smoke/advanced_raw_estimates.csv --output advanced_outputs_smoke/advanced_summary.csv
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
```

## Advanced Pilot Study

```powershell
uv run python -m dml_vs_ps_sim.advanced_run --reps 100 --n-values 250 1000 --scenarios linear_constant nonlinear_constant heterogeneous poor_overlap null_effect instrument_heavy --jobs -1 --output-dir advanced_outputs
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs/advanced_raw_estimates.csv --output advanced_outputs/advanced_summary.csv
```

## Validation

```powershell
uv run pytest
```

