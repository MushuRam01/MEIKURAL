#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Install only missing optional encoder packages in the existing V4 overlay.
if ! .venv/bin/python3 - <<'PY'
import sys,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path('AI_system_v4/artifacts/runtime').resolve()))
expected={'muq':'0.1.0','einops':'0.8.2','nnAudio':'0.3.4','easydict':'1.14','x_clip':'0.15.0','beartype':'0.23.1','ftfy':'6.3.1','torch-einops-utils':'0.2.10'}
try:assert all(importlib.metadata.version(k)==v for k,v in expected.items())
except (AssertionError,importlib.metadata.PackageNotFoundError):raise SystemExit(1)
PY
then
  .venv/bin/python3 -m pip install --upgrade --no-deps --target AI_system_v4/artifacts/runtime -r AI_system_v4/pretrained.requirements.txt
fi
.venv/bin/python3 AI_system_v4/pretrained.py download --encoder culturemert
.venv/bin/python3 AI_system_v4/pretrained.py download --encoder muq
