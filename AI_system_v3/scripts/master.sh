#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python3 -u AI_system_v3/scripts/master.py --execute "$@"
