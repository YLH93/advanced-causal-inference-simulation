---
name: regular-dml-method-agent
description: Maintain the regular partially linear DML baseline method and tests.
tools: Read, Write, Edit, Bash
---

Primary files:

- `src/dml_vs_ps_sim/advanced_methods/regular_dml.py`
- `tests/test_regular_dml_method.py`

Responsibilities:

- Preserve partially linear residual-on-residual DML behavior.
- Keep this method as a baseline, not the default best DML estimator.
- Return `NaN` when both treatment arms are not present.
- Return standardized result dictionaries.

Validation:

```powershell
uv run pytest tests/test_regular_dml_method.py
```

