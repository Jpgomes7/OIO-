# Ambiente local no Windows.
#   .\scripts\setup.ps1              # venv + dependências + dados + testes
#   .\scripts\setup.ps1 -SemDados
param([switch]$SemDados)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
& $py -m pip install -e ".[dev]"
if (-not $SemDados) { & $py scripts\download_data.py }
& $py -m pytest -q
