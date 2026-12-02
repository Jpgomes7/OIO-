#!/usr/bin/env bash
# Ambiente local (Linux/macOS/Raspberry Pi OS).
#   ./scripts/setup.sh              # venv + dependências + dados + testes
#   ./scripts/setup.sh --sem-dados
#   ./scripts/setup.sh --pi         # só o necessário para inferência no Raspberry Pi
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python
$PY -m pip install --upgrade pip
if [ "${1:-}" = "--pi" ]; then
    $PY -m pip install -e ".[pi]"
    echo "Pronto para inferência: $PY scripts/pi_inferencia.py --camera"
    exit 0
fi
$PY -m pip install -r requirements.txt
$PY -m pip install -e ".[dev]"
[ "${1:-}" = "--sem-dados" ] || $PY scripts/download_data.py
$PY -m pytest -q
