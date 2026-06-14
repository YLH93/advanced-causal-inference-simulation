# Agent Usage Guide

This repository ships with project-scoped files for Codex, Claude Code, and GitHub coding agents.

## Codex

Reference the repo-scoped skill directly in chat:

```text
[$advanced-causal-simulation](.codex/skills/advanced-causal-simulation/SKILL.md)
Run an advanced smoke study and regenerate report figures.
```

To install globally for Codex discovery, copy the folder:

```powershell
Copy-Item -Recurse .codex\skills\advanced-causal-simulation $env:USERPROFILE\.codex\skills\
```

Then ask:

```text
Use the advanced-causal-simulation skill to compare DR-DML, AIPTW, Regular DML, and BART.
```

## Claude Code

Claude Code can use the project guide and project agents when launched from the repository root.

Useful prompts:

```text
Use the causal-data-agent to inspect or extend the advanced DGP.
```

```text
Use the dr-dml-method-agent to improve the best DML estimator and update tests.
```

```text
Use the causal-report-agent to regenerate figures and update the Markdown reports.
```

The project agents live in:

```text
.claude/agents/
```

The Claude-compatible skill package lives in:

```text
.claude/skills/advanced-causal-simulation/SKILL.md
```

## GitHub / Copilot Coding Agent

GitHub coding agents and Copilot-style tools should read:

```text
AGENTS.md
.github/copilot-instructions.md
```

Recommended issue prompt:

```text
Use AGENTS.md. Run the advanced causal simulation smoke study, summarize advanced_outputs_smoke/advanced_summary.csv, regenerate reports/figures, and update the Markdown reports if needed.
```

## Standard Smoke Validation

```powershell
uv run pytest
uv run python -m dml_vs_ps_sim.advanced_run --reps 2 --n-values 120 --scenarios linear_constant heterogeneous --jobs 1 --output-dir advanced_outputs_smoke --batch-size 1 --overwrite
uv run python -m dml_vs_ps_sim.advanced_summarize --input advanced_outputs_smoke/advanced_raw_estimates.csv --output advanced_outputs_smoke/advanced_summary.csv
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
```

