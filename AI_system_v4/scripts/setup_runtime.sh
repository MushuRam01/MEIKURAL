#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
test -x .venv/bin/python3 || { echo 'Use the existing root .venv first.' >&2; exit 1; }
if ! .venv/bin/python3 - <<'PY'
import importlib.metadata,sys
from pathlib import Path
sys.path.insert(0,str(Path('AI_system_v4/artifacts/runtime').resolve()))
expected={'transformers':'4.57.6','tokenizers':'0.22.2','pydantic':'2.12.5','pydantic_core':'2.41.5','annotated-types':'0.7.0','typing-inspection':'0.4.2','torchvision':'0.24.0+cu126'}
try:assert all(importlib.metadata.version(k)==v for k,v in expected.items())
except (AssertionError,importlib.metadata.PackageNotFoundError):raise SystemExit(1)
PY
then
  .venv/bin/python3 -m pip install --upgrade --target AI_system_v4/artifacts/runtime --no-deps -r AI_system_v4/runtime.requirements.txt
fi
.venv/bin/python3 - <<'PY'
import sys
sys.path.insert(0,'AI_system_v4')
import bootstrap
from meikural.llm import prepare_model,verify_model
try:result=verify_model()
except FileNotFoundError:result=prepare_model()
print('Verified V4 runtime and pinned model:',result['model_id'],result['revision'])
PY
