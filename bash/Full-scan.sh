#!/usr/bin/env bash
# Query-time LLM Full-Scan baseline. No memory index is constructed: every raw
# session is independently judged by the LLM for every query.
#
# OpenAI:
#   OPENAI_API_KEY=... bash bash/Full-scan.sh
# vLLM / an OpenAI-compatible open model:
#   VLLM_API_KEY=token LLM_PROVIDER=vllm \
#   LLM_BASE_URL=http://localhost:8000/v1 \
#   FULL_SCAN_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 bash bash/Full-scan.sh

set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
DATA="${DATA:-/mnt/disk1/shan/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json}"
OUT="${OUT:-$RM_ROOT/artifacts/full-scan}"
LIMIT="${LIMIT:-3}"
TOP_K="${TOP_K:-10}"
WORKERS="${WORKERS:-8}"
LLM_PROVIDER="${LLM_PROVIDER:-openai}"
LLM_BASE_URL="${LLM_BASE_URL:-}"
LLM_API_KEY_ENV="${LLM_API_KEY_ENV:-OPENAI_API_KEY}"
FULL_SCAN_MODEL="${FULL_SCAN_MODEL:-gpt-5-mini}"
FULL_SCAN_REASONING_EFFORT="${FULL_SCAN_REASONING_EFFORT:-minimal}"
FULL_SCAN_MAX_COMPLETION_TOKENS="${FULL_SCAN_MAX_COMPLETION_TOKENS:-256}"
REUSE_RESULT="${REUSE_RESULT:-0}"

[[ -x "$RM_PY" ]] || { echo "Python executable is unavailable: $RM_PY" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "Dataset is unavailable: $DATA" >&2; exit 1; }
[[ "$LIMIT" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'LIMIT must be nonnegative.' >&2; exit 1; }
[[ "$TOP_K" =~ ^[1-9][0-9]*$ ]] || { echo 'TOP_K must be positive.' >&2; exit 1; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'WORKERS must be positive.' >&2; exit 1; }
case "$LLM_PROVIDER" in openai|vllm) ;; *) echo 'LLM_PROVIDER must be openai or vllm.' >&2; exit 1;; esac
[[ -n "${!LLM_API_KEY_ENV:-}" ]] || { echo "Set $LLM_API_KEY_ENV." >&2; exit 1; }
if [[ "$LLM_PROVIDER" == vllm && -z "$LLM_BASE_URL" ]]; then
  echo 'LLM_BASE_URL is required for vLLM (for example http://localhost:8000/v1).' >&2
  exit 1
fi

mkdir -p "$OUT/prepared"
prepare_args=()
if [[ "$LIMIT" != 0 ]]; then prepare_args+=(--limit "$LIMIT"); fi
model_args=(--llm-provider "$LLM_PROVIDER" --api-key-env "$LLM_API_KEY_ENV")
if [[ -n "$LLM_BASE_URL" ]]; then model_args+=(--base-url "$LLM_BASE_URL"); fi
reuse_args=()
if [[ "$REUSE_RESULT" == 1 ]]; then reuse_args+=(--reuse-result); fi

PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m experiments.run_longmemeval prepare \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --manifest "$OUT/prepared/manifest.json" \
  "${prepare_args[@]}"

# There is deliberately no build-index stage. The command makes one relevance
# LLM call per raw session, per query, and checkpoints each completed query.
PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m experiments.run_longmemeval full-scan \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --output-root "$OUT" \
  --model "$FULL_SCAN_MODEL" \
  --top-k "$TOP_K" \
  --workers "$WORKERS" \
  --reasoning-effort "$FULL_SCAN_REASONING_EFFORT" \
  --max-completion-tokens "$FULL_SCAN_MAX_COMPLETION_TOKENS" \
  "${model_args[@]}" \
  "${reuse_args[@]}"
