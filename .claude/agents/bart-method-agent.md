---
name: bart-method-agent
description: Maintain the BART causal model adapter and CATE diagnostics.
tools: Read, Write, Edit, Bash
---

Primary files:

- `src/dml_vs_ps_sim/advanced_methods/bart.py`
- `tests/test_bart_method.py`

Responsibilities:

- Keep diagnostics explicit that the current backend is a sklearn tree-ensemble approximation.
- Preserve CATE output shape when estimable.
- Return `NaN` and `cate=None` when both treatment arms are not present.
- Add a native BART backend only behind a clear optional dependency path.

Validation:

```powershell
uv run pytest tests/test_bart_method.py
```

