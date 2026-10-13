#!/usr/bin/env bash
# Query-time LLM Full-Scan baseline for LongMemEval, BEAM-100K, and MemBench.
# Every raw session is independently judged by the LLM for every query.
#
# OpenAI:
#   OPENAI_API_KEY=... bash bash/Full-scan.sh
# One benchmark: BENCHMARKS="beam" bash bash/Full-scan.sh
# Custom single dataset (also used by the workload test-set wrapper):
#   DATA=/path/to/dataset.json OUT=/path/to/output bash bash/Full-scan.sh
# vLLM / an OpenAI-compatible open model:
#   VLLM_API_KEY=token LLM_PROVIDER=vllm \
#   LLM_BASE_URL=http://localhost:8000/v1 \
#   FULL_SCAN_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 bash bash/Full-scan.sh

set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
ARTIFACTS="${ARTIFACT_ROOT:-$RM_ROOT/artifacts}"
BENCHMARK_ROOT="${BENCHMARK_ROOT:-/mnt/disk1/shan/AgentMemoryBench}"
LONGMEMEVAL_DATA="${LONGMEMEVAL_DATA:-$BENCHMARK_ROOT/LongMemEval/data/longmemeval_s_cleaned.json}"
BEAM_DATA="${BEAM_DATA:-$ARTIFACTS/beam/input/dataset.json}"
MEMBENCH_DATA="${MEMBENCH_DATA:-$ARTIFACTS/membench/input/dataset.json}"
BENCHMARKS="${BENCHMARKS:-longmemeval beam membench}"
LIMIT="${LIMIT:-0}"
TOP_K="${TOP_K:-10}"
WORKERS="${WORKERS:-32}"
LLM_PROVIDER="${LLM_PROVIDER:-openai}"
LLM_BASE_URL="${LLM_BASE_URL:-}"
LLM_API_KEY_ENV="${LLM_API_KEY_ENV:-OPENAI_API_KEY}"
FULL_SCAN_MODEL="${FULL_SCAN_MODEL:-gpt-5-mini}"
FULL_SCAN_REASONING_EFFORT="${FULL_SCAN_REASONING_EFFORT:-minimal}"
FULL_SCAN_MAX_COMPLETION_TOKENS="${FULL_SCAN_MAX_COMPLETION_TOKENS:-256}"
REUSE_RESULT="${REUSE_RESULT:-1}"

[[ -x "$RM_PY" ]] || { echo "Python executable is unavailable: $RM_PY" >&2; exit 1; }
[[ "$LIMIT" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'LIMIT must be nonnegative.' >&2; exit 1; }
[[ "$TOP_K" =~ ^[1-9][0-9]*$ ]] || { echo 'TOP_K must be positive.' >&2; exit 1; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'WORKERS must be positive.' >&2; exit 1; }
[[ "$REUSE_RESULT" =~ ^[01]$ ]] || { echo 'REUSE_RESULT must be 0 or 1.' >&2; exit 1; }
case "$LLM_PROVIDER" in openai|vllm) ;; *) echo 'LLM_PROVIDER must be openai or vllm.' >&2; exit 1;; esac
[[ -n "${!LLM_API_KEY_ENV:-}" ]] || { echo "Set $LLM_API_KEY_ENV." >&2; exit 1; }
if [[ "$LLM_PROVIDER" == vllm && -z "$LLM_BASE_URL" ]]; then
  echo 'LLM_BASE_URL is required for vLLM (for example http://localhost:8000/v1).' >&2
  exit 1
fi

datasets=()
outputs=()
labels=()
if [[ -n "${DATA:-}" ]]; then
  datasets+=("$DATA")
  outputs+=("${OUT:-$ARTIFACTS/full-scan}")
  labels+=("custom")
else
  read -r -a benchmark_list <<< "$BENCHMARKS"
  (( ${#benchmark_list[@]} > 0 )) || { echo 'BENCHMARKS must not be empty.' >&2; exit 1; }
  output_root="${OUT_ROOT:-${OUT:-$ARTIFACTS}}"
  for benchmark in "${benchmark_list[@]}"; do
    case "$benchmark" in
      longmemeval) dataset="$LONGMEMEVAL_DATA"; run_dir="longmemeval" ;;
      beam) dataset="$BEAM_DATA"; run_dir="beam/100K-all" ;;
      membench) dataset="$MEMBENCH_DATA"; run_dir="membench/smoke-aggregative" ;;
      *) echo "Unsupported benchmark: $benchmark" >&2; exit 1 ;;
    esac
    datasets+=("$dataset")
    outputs+=("$output_root/$run_dir/full-scan")
    labels+=("$benchmark")
  done
fi
for dataset in "${datasets[@]}"; do
  [[ -f "$dataset" ]] || { echo "Dataset is unavailable: $dataset" >&2; exit 1; }
done

prepare_args=()
if [[ "$LIMIT" != 0 ]]; then prepare_args+=(--limit "$LIMIT"); fi
model_args=(--llm-provider "$LLM_PROVIDER" --api-key-env "$LLM_API_KEY_ENV")
if [[ -n "$LLM_BASE_URL" ]]; then model_args+=(--base-url "$LLM_BASE_URL"); fi
reuse_args=()
if [[ "$REUSE_RESULT" == 1 ]]; then reuse_args+=(--reuse-result); fi

for i in "${!datasets[@]}"; do
  dataset="${datasets[$i]}"
  output="${outputs[$i]}"
  printf '\n[full-scan] %s\n  dataset: %s\n  output:  %s\n' "${labels[$i]}" "$dataset" "$output"
  mkdir -p "$output/prepared"
  PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m experiments.run_longmemeval prepare \
    --dataset "$dataset" \
    --safe-corpus "$output/prepared/safe-corpus.json" \
    --mapping "$output/prepared/mapping.json" \
    --manifest "$output/prepared/manifest.json" \
    "${prepare_args[@]}"

  # Each completed query is checkpointed for a later run.
  PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m experiments.run_longmemeval full-scan \
    --dataset "$dataset" \
    --safe-corpus "$output/prepared/safe-corpus.json" \
    --mapping "$output/prepared/mapping.json" \
    --output-root "$output" \
    --model "$FULL_SCAN_MODEL" \
    --top-k "$TOP_K" \
    --workers "$WORKERS" \
    --reasoning-effort "$FULL_SCAN_REASONING_EFFORT" \
    --max-completion-tokens "$FULL_SCAN_MAX_COMPLETION_TOKENS" \
    "${model_args[@]}" \
    "${reuse_args[@]}"

  "$RM_PY" "$RM_ROOT/src/experiments/exp1_retrieval/evaluate.py" \
    --retrieval "$output/retrieval.json" \
    --dataset "$dataset" \
    --output "$output/evaluation.json" \
    --k 1 5 10
  printf 'Retrieval: %s\nEvaluation: %s\n' "$output/retrieval.json" "$output/evaluation.json"
done
