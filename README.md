# DML vs Propensity Score Simulation

This project simulates ATE estimation for a continuous outcome with 100 covariates:

- 94 noise covariates
- 2 binary signal covariates
- 4 continuous signal covariates
- linear, nonlinear, and interaction effects in the outcome
- nonlinear treatment assignment with preserved overlap

The methods compared are:

- Double machine learning with gradient boosting nuisance models
- Propensity score matching with gradient boosted propensity scores
- IPTW with gradient boosted propensity scores
- Naive linear regression
- Covariate-adjusted linear regression

The true ATE is fixed at `2.0`.

## Setup

```powershell
uv sync --dev
```

If your shell cannot access the default `uv` cache or Temp folders, set local paths first:

```powershell
New-Item -ItemType Directory -Force -Path .tmp
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
```

## Run the Full Simulation

```powershell
uv run python -m dml_vs_ps_sim.run --reps 1000 --n-values 100 1000 10000 --jobs -1
uv run python -m dml_vs_ps_sim.summarize
uv run python -m dml_vs_ps_sim.plot
```

The default output directory is `outputs/`.

## Fast Smoke Run

```powershell
uv run python -m dml_vs_ps_sim.run --reps 2 --n-values 100 --jobs 1 --output-dir outputs_smoke --overwrite
uv run python -m dml_vs_ps_sim.summarize --input outputs_smoke/raw_estimates.csv --output outputs_smoke/summary.csv
uv run python -m dml_vs_ps_sim.plot --input outputs_smoke/raw_estimates.csv --summary outputs_smoke/summary.csv --output-dir outputs_smoke/plots
```

## Tests

```powershell
uv run pytest
```

## Advanced Multi-Agent Simulation

The advanced study is organized as separate agent-owned modules:

- Data simulation: `dml_vs_ps_sim.advanced_dgp`
- Doubly robust DML: `dml_vs_ps_sim.advanced_methods.dr_dml`
- Augmented IPTW: `dml_vs_ps_sim.advanced_methods.aiptw`
- Regular DML: `dml_vs_ps_sim.advanced_methods.regular_dml`
- BART causal model adapter: `dml_vs_ps_sim.advanced_methods.bart`
- Summary/report design: `advanced_multi_agent_causal_simulation.md`

The default best-performing DML candidate is `Doubly Robust DML`, exposed as
`BEST_DML_ESTIMATOR`. It uses a cross-fitted AIPW/orthogonal score with:

- separate treated/control outcome nuisance models
- a gradient-boosted propensity nuisance model
- validation-selected gradient-boosting profiles when fold sizes are large enough
- stable balanced gradient boosting for small fold sizes
- propensity clipping
- normalized IPW corrections by default
- stratified folds and repeated cross-fitting
- nuisance-profile, nuisance-loss, repeat-split, and standard-error diagnostics

Run a small advanced study:

```powershell
uv run python -m dml_vs_ps_sim.advanced_run --reps 10 --n-values 250 --scenarios linear_constant heterogeneous null_effect --jobs 1 --output-dir advanced_outputs
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs/advanced_raw_estimates.csv --output advanced_outputs/advanced_summary.csv
```

## Agent Integrations

This repository includes project-scoped agent files for GitHub-hosted reuse:

- General coding-agent guide: `AGENTS.md`
- Codex skill: `.codex/skills/advanced-causal-simulation/SKILL.md`
- Claude Code agents: `.claude/agents/`
- Claude-compatible skill: `.claude/skills/advanced-causal-simulation/SKILL.md`
- GitHub/Copilot instructions: `.github/copilot-instructions.md`
- Usage examples: `docs/agent-usage.md`
- Publishing checklist: `docs/github-publishing.md`

## Notes

The full `1000 x 3` simulation is computationally expensive, especially for `n = 10000`.
The runner writes per-sample-size checkpoint files under `outputs/checkpoints/` and skips
completed repetitions when rerun without `--overwrite`.
