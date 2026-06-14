# GitHub Publishing Checklist

This workspace currently contains repo-scoped agent files, but the local folder may not itself be a Git checkout. To publish the agent mapping, commit these paths into your GitHub repository:

```text
AGENTS.md
README.md
.codex/skills/advanced-causal-simulation/
.claude/agents/
.claude/skills/advanced-causal-simulation/
.github/copilot-instructions.md
docs/agent-usage.md
docs/github-publishing.md
```

Recommended validation before pushing:

```powershell
uv run pytest
powershell -NoProfile -ExecutionPolicy Bypass -File .codex\skills\advanced-causal-simulation\scripts\run_advanced_smoke.ps1
```

If this folder is already copied into a Git repo:

```powershell
git status
git add AGENTS.md README.md .codex .claude .github docs
git commit -m "Add agent integrations for advanced causal simulation"
git push
```

If you are starting a new repo, create the GitHub repository first, then add its remote:

```powershell
git init
git add .
git commit -m "Initial advanced causal simulation project"
git branch -M main
git remote add origin https://github.com/<owner>/<repo>.git
git push -u origin main
```

