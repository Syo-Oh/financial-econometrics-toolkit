# Runs every quality check: lock file, lint, formatting, types and tests.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\check.ps1 [-Fast] [-Coverage]
param(
    [switch]$Fast,      # skip tests marked slow
    [switch]$Coverage   # measure test coverage
)

Set-Location (Split-Path -Parent $PSScriptRoot)
$failed = @()

function Invoke-Check([string]$Name, [string[]]$Arguments) {
    Write-Host "`n== $Name" -ForegroundColor Cyan
    & uv $Arguments
    if ($LASTEXITCODE -ne 0) { $script:failed += $Name }
}

$pytest = @("run", "pytest", "-q", "-n", "auto")
if ($Fast) { $pytest += @("-m", "not slow") }
if ($Coverage) { $pytest += @("--cov", "--cov-report=term") }

Invoke-Check "Lock file" @("lock", "--check")
Invoke-Check "Lint" @("run", "ruff", "check", ".")
Invoke-Check "Format" @("run", "ruff", "format", "--check", ".")
Invoke-Check "Types" @("run", "mypy")
Invoke-Check "Tests" $pytest

if ($failed.Count -gt 0) {
    Write-Host "`nFailed: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}
Write-Host "`nAll checks passed." -ForegroundColor Green
