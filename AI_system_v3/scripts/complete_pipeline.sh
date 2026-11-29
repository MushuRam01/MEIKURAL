#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python3 AI_system_v3/run.py pipeline --stage all --execute
