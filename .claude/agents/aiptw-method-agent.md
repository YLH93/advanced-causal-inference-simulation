---
name: aiptw-method-agent
description: Maintain the augmented IPTW/AIPW causal method module and tests.
tools: Read, Write, Edit, Bash
---

Primary files:

- `src/dml_vs_ps_sim/advanced_methods/aiptw.py`
- `tests/test_aiptw_method.py`

Responsibilities:

- Preserve non-cross-fitted AIPW behavior for comparison with DR-DML.
- Use clipped gradient-boosted propensity scores.
- Keep treated/control outcome regressions separate.
- Return standardized result dictionaries.

Validation:

```powershell
uv run pytest tests/test_aiptw_method.py
```

