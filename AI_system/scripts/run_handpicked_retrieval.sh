#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="$PWD/.venv/bin/python3"
export PYTHONPATH="$PWD/AI_system/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
RUN_DIR="$PWD/AI_system/artifacts/runs/retrieval_handpicked_v2"
mkdir -p "$RUN_DIR"
"$PYTHON" -m pip install -r AI_system/requirements.txt > "$RUN_DIR/pip_install.log" 2>&1
"$PYTHON" -m pip check
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.cuda.get_device_name(0))"
"$PYTHON" -m pytest -q AI_system/tests > "$RUN_DIR/tests.log" 2>&1
"$PYTHON" -u -m ragsense.evaluation.handpicked audit --config AI_system/configs/handpicked_v2.json > "$RUN_DIR/audit.log" 2>&1
"$PYTHON" -u -m ragsense.evaluation.handpicked extract-development --config AI_system/configs/handpicked_v2.json --all > "$RUN_DIR/extraction.log" 2>&1
for EXPERIMENT in primary combined; do
  "$PYTHON" -u -m ragsense.retrieval.index --config AI_system/configs/retrieval_handpicked_v2.json --experiment "$EXPERIMENT" > "$RUN_DIR/index_${EXPERIMENT}.log" 2>&1
  if [[ ! -f "AI_system/artifacts/retrieval/retrieval_handpicked_v2/$EXPERIMENT/selection.json" ]]; then
    "$PYTHON" -u -m ragsense.evaluation.retrieval --config AI_system/configs/retrieval_handpicked_v2.json --experiment "$EXPERIMENT" --split validation --freeze > "$RUN_DIR/validation_${EXPERIMENT}.log" 2>&1
  fi
done
for EXPERIMENT in primary combined; do
  "$PYTHON" -u -m ragsense.evaluation.handpicked evaluate --config AI_system/configs/handpicked_v2.json --experiment "$EXPERIMENT" > "$RUN_DIR/handpicked_${EXPERIMENT}.log" 2>&1
done
