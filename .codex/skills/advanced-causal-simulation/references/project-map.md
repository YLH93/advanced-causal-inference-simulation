# Project Map

## Simulation Modules

- Baseline DGP: `src/dml_vs_ps_sim/dgp.py`
- Baseline estimators: `src/dml_vs_ps_sim/estimators.py`
- Baseline runner: `src/dml_vs_ps_sim/run.py`
- Advanced DGP: `src/dml_vs_ps_sim/advanced_dgp.py`
- Advanced orchestration: `src/dml_vs_ps_sim/advanced_simulation.py`
- Advanced runner: `src/dml_vs_ps_sim/advanced_run.py`
- Advanced summarizer: `src/dml_vs_ps_sim/advanced_summarize.py`
- Figure generator: `src/dml_vs_ps_sim/advanced_report_figures.py`

## Advanced Method Agents

- Best DML / DR-DML: `src/dml_vs_ps_sim/advanced_methods/dr_dml.py`
- AIPTW: `src/dml_vs_ps_sim/advanced_methods/aiptw.py`
- Regular DML: `src/dml_vs_ps_sim/advanced_methods/regular_dml.py`
- BART adapter: `src/dml_vs_ps_sim/advanced_methods/bart.py`
- Registry: `src/dml_vs_ps_sim/advanced_methods/__init__.py`

## Reports

- Study plan: `advanced_causal_inference_simulation.md`
- Multi-agent architecture: `advanced_multi_agent_causal_simulation.md`
- Best DML design: `advanced_dml_design.md`
- Baseline notebook report: `DML_vs_PS_simulation_report.ipynb`
- Figures: `reports/figures/`

## Agent Distribution Files

- General agent guide: `AGENTS.md`
- Codex skill: `.codex/skills/advanced-causal-simulation/SKILL.md`
- Claude Code agents: `.claude/agents/`
- Claude-compatible skill: `.claude/skills/advanced-causal-simulation/SKILL.md`
- GitHub/Copilot instructions: `.github/copilot-instructions.md`
- Usage guide: `docs/agent-usage.md`

