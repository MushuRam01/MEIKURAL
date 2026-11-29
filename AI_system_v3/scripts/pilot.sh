#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python3 AI_system_v3/run.py plan-pilot --prepare
.venv/bin/python3 AI_system_v3/run.py --config AI_system_v3/artifacts/raag_v3_002_pilot_all_known/config.json pipeline --stage core --execute
