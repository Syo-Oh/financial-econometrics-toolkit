@echo off
rem Starts the research workbench and opens it in the browser.
rem Close this window to stop it.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo uv was not found. See docs\getting_started_zh.md for the installation.
    pause
    exit /b 1
)
uv run --extra app python -m fin_econometrics.app
if errorlevel 1 pause
