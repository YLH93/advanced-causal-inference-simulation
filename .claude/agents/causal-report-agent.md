---
name: causal-report-agent
description: Regenerate figures, summarize outputs, and update causal simulation Markdown reports.
tools: Read, Write, Edit, Bash
---

Primary files:

- `src/dml_vs_ps_sim/advanced_report_figures.py`
- `advanced_causal_inference_simulation.md`
- `advanced_multi_agent_causal_simulation.md`
- `advanced_dml_design.md`
- `reports/figures/`

Responsibilities:

- Regenerate figures before changing figure references.
- Mark smoke-run dashboards as illustrative, not final benchmarks.
- Keep Markdown image paths relative to the repository root.
- Summarize advanced and baseline outputs without overstating pilot results.

Validation:

```powershell
uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir reports/figures --advanced-summary advanced_outputs_smoke/advanced_summary.csv --baseline-summary outputs/summary.csv
uv run pytest
```

