#!/usr/bin/env bash
# Serve BAAI/bge-m3 as an OpenAI-compatible dense embedding endpoint for the
# workload-analysis harness. This is intentionally separate from the Qwen chat
# server on port 8000: one vLLM OpenAI-compatible server serves one model.
#
# Usage:
#   export VLLM_API_KEY=token
#   bash bash/Serve-bge-m3-embedding.sh
#
# Override, for example:
#   EMBEDDING_PORT=8011 CUDA_VISIBLE_DEVICES=1 bash bash/Serve-bge-m3-embedding.sh

set -euo pipefail

VLLM_BIN="${VLLM_BIN:-vllm}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-m3}"
EMBEDDING_HOST="${EMBEDDING_HOST:-0.0.0.0}"
EMBEDDING_PORT="${EMBEDDING_PORT:-8001}"
VLLM_API_KEY="${VLLM_API_KEY:-}"

[[ -n "$VLLM_API_KEY" ]] || { echo 'Set VLLM_API_KEY before starting the embedding server.' >&2; exit 1; }
command -v "$VLLM_BIN" >/dev/null || { echo "vLLM executable not found: $VLLM_BIN" >&2; exit 1; }

exec "$VLLM_BIN" serve "$EMBEDDING_MODEL" \
  --host "$EMBEDDING_HOST" \
  --port "$EMBEDDING_PORT" \
  --api-key "$VLLM_API_KEY" \
  --runner pooling \
  --hf-overrides '{"architectures": ["BgeM3EmbeddingModel"]}' \
  --pooler-config.task embed
