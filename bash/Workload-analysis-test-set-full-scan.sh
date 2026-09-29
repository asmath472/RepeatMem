#!/usr/bin/env bash
# Run Full-Scan only on the fixed three-corpus workload-analysis test set.
# Each query sequentially LLM-scores every raw session in its own corpus.

set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_ROOT="$RM_ROOT/artifacts/workload-analysis-test-set"
RUN_ROOT="$TEST_ROOT/full-scan"

# Defaults target the local vLLM service. Override these connection/model values
# to use OpenAI, but the input and output are intentionally fixed to TEST_ROOT.
LLM_PROVIDER="${LLM_PROVIDER:-vllm}"
if [[ "$LLM_PROVIDER" == "vllm" ]]; then
  LLM_API_KEY_ENV="${LLM_API_KEY_ENV:-VLLM_API_KEY}"
  LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
  FULL_SCAN_MODEL="${FULL_SCAN_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
else
  LLM_API_KEY_ENV="${LLM_API_KEY_ENV:-OPENAI_API_KEY}"
  LLM_BASE_URL="${LLM_BASE_URL:-}"
  FULL_SCAN_MODEL="${FULL_SCAN_MODEL:-gpt-5-mini}"
fi

case "$LLM_PROVIDER" in
  openai|vllm) ;;
  *) echo 'LLM_PROVIDER must be openai or vllm.' >&2; exit 1 ;;
esac
[[ -n "${!LLM_API_KEY_ENV:-}" ]] || { echo "Set $LLM_API_KEY_ENV." >&2; exit 1; }

for benchmark in longmemeval beam membench; do
  dataset="$TEST_ROOT/$benchmark/dataset.json"
  [[ -f "$dataset" ]] || { echo "Missing workload dataset: $dataset" >&2; exit 1; }
  printf '\n=== Full-Scan workload: %s (all corpus-query pairs, workers=1) ===\n' "$benchmark"
  DATA="$dataset" \
  OUT="$RUN_ROOT/$benchmark" \
  LIMIT=0 \
  WORKERS=1 \
  LLM_PROVIDER="$LLM_PROVIDER" \
  LLM_API_KEY_ENV="$LLM_API_KEY_ENV" \
  LLM_BASE_URL="$LLM_BASE_URL" \
  FULL_SCAN_MODEL="$FULL_SCAN_MODEL" \
  bash "$RM_ROOT/bash/Full-scan.sh"
done
