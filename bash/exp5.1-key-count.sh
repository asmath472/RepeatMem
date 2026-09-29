#!/usr/bin/env bash
# Sample 1,000 LongMemEval-S sessions (both roles) and 1,000 TREC-COVID documents.
# Usage: export OPENAI_API_KEY=...; bash bash/exp5.1-key-count.sh
# Optional: OUT=... MODEL=... TOKENIZER=... WORKERS=... PROVIDER=vllm BASE_URL=...
# Set LONGMEMEVAL_SAMPLE_SIZE=0 TREC_SAMPLE_SIZE=0 for the full datasets.
set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
LONGMEMEVAL="${LONGMEMEVAL:-/mnt/disk1/shan/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json}"
OUT="${OUT:-$RM_ROOT/artifacts/exp5.1-key-count-sample1000}"
MODEL="${MODEL:-gpt-5-mini}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
WORKERS="${WORKERS:-12}"
PROVIDER="${PROVIDER:-openai}"
BASE_URL="${BASE_URL:-}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
TREC_REVISION="${TREC_REVISION:-main}"
MAX_LONGMEMEVAL_CORPORA="${MAX_LONGMEMEVAL_CORPORA:-0}"
MAX_TREC_DOCUMENTS="${MAX_TREC_DOCUMENTS:-0}"
LONGMEMEVAL_SAMPLE_SIZE="${LONGMEMEVAL_SAMPLE_SIZE:-1000}"
TREC_SAMPLE_SIZE="${TREC_SAMPLE_SIZE:-1000}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
REASONING_EFFORT="${REASONING_EFFORT:-minimal}"
MAX_SESSION_CHARS="${MAX_SESSION_CHARS:-12000}"
NER_MAX_COMPLETION_TOKENS="${NER_MAX_COMPLETION_TOKENS:-512}"

[[ -x "$RM_PY" ]] || { echo "Python executable not found: $RM_PY" >&2; exit 1; }
[[ -f "$LONGMEMEVAL" ]] || { echo "LongMemEval file not found: $LONGMEMEVAL" >&2; exit 1; }
[[ -n "${!API_KEY_ENV:-}" ]] || { echo "Set $API_KEY_ENV before running" >&2; exit 1; }
"$RM_PY" -c 'import datasets, transformers, openai, tqdm' || {
  echo "Install experiment dependencies: $RM_PY -m pip install datasets transformers openai tqdm" >&2
  exit 1
}

args=(
  --longmemeval "$LONGMEMEVAL" --output "$OUT"
  --trec-revision "$TREC_REVISION" --tokenizer "$TOKENIZER"
  --model "$MODEL" --reasoning-effort "$REASONING_EFFORT"
  --max-session-chars "$MAX_SESSION_CHARS"
  --ner-max-completion-tokens "$NER_MAX_COMPLETION_TOKENS"
  --workers "$WORKERS" --provider "$PROVIDER" --api-key-env "$API_KEY_ENV"
  --max-longmemeval-corpora "$MAX_LONGMEMEVAL_CORPORA"
  --max-trec-documents "$MAX_TREC_DOCUMENTS"
  --longmemeval-sample-size "$LONGMEMEVAL_SAMPLE_SIZE"
  --trec-sample-size "$TREC_SAMPLE_SIZE" --sample-seed "$SAMPLE_SEED"
)
if [[ -n "$BASE_URL" ]]; then args+=(--base-url "$BASE_URL"); fi
"$RM_PY" "$RM_ROOT/src/experiments/exp5.1.key-count/count_keys.py" "${args[@]}"
