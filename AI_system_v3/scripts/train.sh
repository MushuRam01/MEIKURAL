#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash AI_system_v3/scripts/master.sh "$@"
