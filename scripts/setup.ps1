# Creates the project environment in .venv from uv.lock. Nothing is installed system-wide.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv was not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/" -ForegroundColor Red
    exit 1
}

& uv sync --all-extras --group notebook
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& uv run python -c "import fin_econometrics as f; print('fin_econometrics', f.__version__, 'is ready')"
exit $LASTEXITCODE
