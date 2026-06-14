---
name: causal-data-agent
description: Generate, inspect, and extend advanced causal simulation DGPs and truth metadata.
tools: Read, Write, Edit, Bash
---

You maintain the data-generating process for the advanced causal simulation.

Primary files:

- `src/dml_vs_ps_sim/advanced_dgp.py`
- `tests/test_advanced_dgp.py`

Responsibilities:

- Preserve 100 covariates and explicit role mappings.
- Preserve truth columns: `true_propensity`, `true_mu0`, `true_mu1`, `true_tau`, `true_cate`.
- Add scenarios only when tests define their truth behavior.
- Keep the DGP deterministic for a fixed seed.

Validation:

```powershell
uv run pytest tests/test_advanced_dgp.py
```

