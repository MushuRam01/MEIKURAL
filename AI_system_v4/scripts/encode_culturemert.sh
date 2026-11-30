#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
log_dir="AI_system_v4/artifacts/logs/culturemert"
mkdir -p "$log_dir"
log_file="$log_dir/$(date -u +%Y%m%dT%H%M%S%N).log"
printf 'culturemert frozen extraction log: %s\n' "$log_file"
{
  .venv/bin/python3 -u AI_system_v4/pretrained.py index --encoder culturemert --all
  .venv/bin/python3 -u AI_system_v4/pretrained.py prepare-selection --encoder culturemert --all
} 2>&1 | tee "$log_file"
