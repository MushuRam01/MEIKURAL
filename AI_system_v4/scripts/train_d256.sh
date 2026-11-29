#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
log_dir="AI_system_v4/artifacts/logs/D256"
mkdir -p "$log_dir"
log_file="$log_dir/$(date -u +%Y%m%dT%H%M%S%N).log"
printf 'D256 training log: %s\n' "$log_file"
.venv/bin/python3 -u AI_system_v4/train.py --resume --reuse-existing --embedding-dim 256 2>&1 | tee "$log_file"
