#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ "$#" -ne 1 ]; then
  echo 'Usage: bash AI_system_v3/scripts/serve_llm.sh /path/to/isolated-llm-env/bin/python' >&2
  exit 2
fi
"$1" -c 'import sys; from pathlib import Path; assert Path(sys.prefix).resolve() != Path(".venv").resolve(), "Use an isolated LLM environment; preserve root CUDA Torch"; import vllm; print("LLM serving runtime:", vllm.__version__)'
exec "$1" -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-32B \
  --revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --download-dir AI_system_v3/artifacts/llm_weights \
  --host 127.0.0.1 --port 8768 --dtype bfloat16 \
  --max-model-len 16384 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser hermes
