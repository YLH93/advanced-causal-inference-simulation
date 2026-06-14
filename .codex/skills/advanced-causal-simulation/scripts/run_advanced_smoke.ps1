$ErrorActionPreference = "Stop"

$agentTemp = Join-Path $PWD ".agent-tmp"
$agentCache = Join-Path $agentTemp "uv-cache"
$agentTmp = Join-Path $agentTemp "tmp"
$agentOutput = Join-Path $agentTemp "advanced_outputs_smoke"
$agentFigures = Join-Path $agentTemp "reports\figures"

New-Item -ItemType Directory -Force -Path $agentCache, $agentTmp, $agentOutput, $agentFigures | Out-Null

$env:UV_CACHE_DIR = $agentCache
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
$env:TEMP = $agentTmp
$env:TMP = $agentTmp

function Invoke-Checked {
    param([scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE"
    }
}

Invoke-Checked { uv run python -m dml_vs_ps_sim.advanced_run --reps 2 --n-values 120 --scenarios linear_constant heterogeneous --jobs 1 --output-dir $agentOutput --batch-size 1 --overwrite }
Invoke-Checked { uv run python -m dml_vs_ps_sim.advanced_summarize --input (Join-Path $agentOutput "advanced_raw_estimates.csv") --output (Join-Path $agentOutput "advanced_summary.csv") }
Invoke-Checked { uv run python -m dml_vs_ps_sim.advanced_report_figures --output-dir $agentFigures --advanced-summary (Join-Path $agentOutput "advanced_summary.csv") --baseline-summary outputs/summary.csv }

Write-Output "Advanced smoke outputs: $agentOutput"
Write-Output "Advanced smoke figures: $agentFigures"
