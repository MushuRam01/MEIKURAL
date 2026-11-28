#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="$PWD/.venv/bin/python3"
export PYTHONPATH="$PWD/AI_system/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
mkdir -p AI_system/artifacts/runs/current_system
"$PYTHON" -m pip install -r requirements.txt > AI_system/artifacts/runs/current_system/install.log 2>&1
"$PYTHON" -m pip check
"$PYTHON" -m pytest -q AI_system/tests > AI_system/artifacts/runs/current_system/tests.log 2>&1
"$PYTHON" -u AI_system/run.py build --all > AI_system/artifacts/runs/current_system/build.log 2>&1
printf '%s\n' 'Build/evaluation complete. Start the local app: .venv/bin/python3 AI_system/run.py serve'
