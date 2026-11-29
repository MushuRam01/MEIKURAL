#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Core training is explicit. Other capabilities have separately inspectable stages.
.venv/bin/python3 AI_system_v3/run.py pipeline --stage core --execute
