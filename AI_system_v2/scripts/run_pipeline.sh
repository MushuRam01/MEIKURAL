#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MEIKURAL_PYTHON="$(pwd)/.venv/bin/python3"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
"$MEIKURAL_PYTHON" -m pip install -r AI_system_v2/requirements.txt
"$MEIKURAL_PYTHON" -m pip check
"$MEIKURAL_PYTHON" -m pytest -q AI_system_v2/tests AI_system/tests
"$MEIKURAL_PYTHON" AI_system_v2/run.py audit
"$MEIKURAL_PYTHON" AI_system_v2/run.py prepare --all
"$MEIKURAL_PYTHON" AI_system_v2/run.py train
"$MEIKURAL_PYTHON" AI_system_v2/run.py evaluate
