#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m growlab.doctor --device cuda
.venv/bin/python -m pytest -q
.venv/bin/python -m growlab.suite --tier smoke --tasks recall --device cuda --out runs/smoke-linux --hours 0.1 --execute --resume
