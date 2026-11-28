#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# Full extraction/fitting is user-launched; never invoked by smoke or the server.
.venv/bin/python3 AI_system_v3/run.py audit
.venv/bin/python3 AI_system_v3/run.py prepare --all
.venv/bin/python3 AI_system_v3/run.py train --all --resume
.venv/bin/python3 AI_system_v3/run.py memory
.venv/bin/python3 AI_system_v3/run.py calibrate
.venv/bin/python3 AI_system_v3/run.py evaluate --role selection --all
.venv/bin/python3 AI_system_v3/run.py evaluate --role calibration_fit --all
.venv/bin/python3 AI_system_v3/run.py evaluate --role development_unknown --all
