# Windows setup: creates an isolated venv INSIDE this folder (D:\Projects\drone-follower\.venv). Nothing global.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv")) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests/test_core.py -q
Write-Host "Done. Run the sim:  .\.venv\Scripts\python.exe -m sim.closed_loop --scenario straight"
