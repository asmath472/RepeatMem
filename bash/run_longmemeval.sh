#!/usr/bin/env bash
# RepeatMem: prepare -> build index -> baseline -> augment -> answer -> evaluate
#
# Usage (set the API key in your shell, not in this file):
#   export OPENAI_API_KEY='your_api_key'
#   bash bash/run_longmemeval.sh
#
# Full dataset with all three baselines:
#   LIMIT=0 BASELINES='a_mem mem0 lightmem' bash bash/run_longmemeval.sh
#
# Override the output directory or model:
#   OUT=/path/to/output ANSWER_MODEL=gpt-5-mini bash bash/run_longmemeval.sh
#
# This script makes live API calls and stops on the first failure.
# Index construction reuses valid caches when inputs and settings match.

set -euo pipefail
trap 'printf "\nExecution failed. Check line %s.\n" "$LINENO" >&2' ERR

# ── 1. Run configuration ──────────────────────────────────────────────
# Environment variables override the defaults below.
RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
MD_ROOT="${MD_ROOT:-/mnt/disk1/shan/AgentMemory/MemoryData}"
DATA="${DATA:-/mnt/disk1/shan/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json}"
BASELINE_INDEX_MANIFEST="${BASELINE_INDEX_MANIFEST:-$RM_ROOT/artifacts/baseline_indexes/longmemeval_s/manifest.json}"

LIMIT="${LIMIT:-3}"                 # Number of questions; 0 selects the full dataset
BASELINES="${BASELINES:-mem0}"       # Space-separated choices: a_mem, mem0, lightmem
TOP_K="${TOP_K:-10}"               # Maximum raw sessions per answer
WORKERS="${WORKERS:-4}"             # RepeatMem build and baseline inference workers

EXTRACTOR_MODEL="${EXTRACTOR_MODEL:-gpt-5-nano-2025-08-07}"
SELECTOR_MODEL="${SELECTOR_MODEL:-gpt-5-nano-2025-08-07}"
ANSWER_MODEL="${ANSWER_MODEL:-gpt-5-mini}"

# Use separate default output directories for smoke and full runs.
if [[ "$LIMIT" == "0" ]]; then
  OUT="${OUT:-$RM_ROOT/artifacts/longmemeval}"
else
  OUT="${OUT:-$RM_ROOT/artifacts/smoke$LIMIT}"
fi

# ── 2. Preflight checks ───────────────────────────────────────────
[[ "$LIMIT" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'LIMIT must be a nonnegative integer.' >&2; exit 1; }
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo 'Set OPENAI_API_KEY before running this script.' >&2; exit 1; }
[[ -x "$RM_PY" ]] || { echo "Python executable is missing or not executable: $RM_PY" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "Dataset file not found: $DATA" >&2; exit 1; }
[[ -f "$MD_ROOT/main.py" ]] || { echo "MemoryData main.py not found: $MD_ROOT" >&2; exit 1; }
[[ -f "$BASELINE_INDEX_MANIFEST" ]] || { echo "Baseline index manifest not found: $BASELINE_INDEX_MANIFEST" >&2; exit 1; }

read -r -a baseline_list <<< "$BASELINES"
[[ ${#baseline_list[@]} -gt 0 ]] || { echo 'Specify at least one baseline.' >&2; exit 1; }
for baseline in "${baseline_list[@]}"; do
  case "$baseline" in
    a_mem|mem0|lightmem) ;;
    *) echo "Unsupported baseline: $baseline" >&2; exit 1 ;;
  esac
  [[ -f "$MD_ROOT/config/gpt5_nano/$baseline.yaml" ]] || {
    echo "Baseline configuration file not found: $baseline" >&2
    exit 1
  }
done

# Resolve relative output paths against the current working directory.
OUT="$("$RM_PY" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$OUT")"
SAFE_CORPUS="$OUT/prepared/safe-corpus.json"
MAPPING="$OUT/prepared/mapping.json"
INDEX="$OUT/repeatmem-index.json"
RUNNER="$RM_ROOT/src/run_longmemeval.py"

printf 'Questions: %s (0 = full dataset)\nbaseline: %s\nOutput directory: %s\n' "$LIMIT" "$BASELINES" "$OUT"

# ── 3. Prepare the construction corpus and source ID mapping ───────────────────────
# Exclude questions and answers from construction inputs shared by later stages.
prepare_options=()
if [[ "$LIMIT" != "0" ]]; then
  prepare_options+=(--limit "$LIMIT")
fi

printf '\n[1/6] Prepare data\n'
"$RM_PY" "$RUNNER" prepare \
  --dataset "$DATA" \
  --safe-corpus "$SAFE_CORPUS" \
  --mapping "$MAPPING" \
  --manifest "$OUT/prepared/manifest.json" \
  "${prepare_options[@]}"

# ── 4. Build the RepeatMem index shared across baselines ────────────────
printf '\n[2/6] Build the RepeatMem index\n'
repeatmem_build_started=$SECONDS
repeatmem_build_status=0
"$RM_PY" "$RUNNER" build-index \
  --safe-corpus "$SAFE_CORPUS" \
  --artifact-root "$OUT/index-build" \
  --output-index "$INDEX" \
  --extractor-model "$EXTRACTOR_MODEL" \
  --workers "$WORKERS" || repeatmem_build_status=$?
repeatmem_build_seconds=$((SECONDS - repeatmem_build_started))
printf '[2/6] RepeatMem build wall time: %02d:%02d:%02d (%d seconds)\n' \
  "$((repeatmem_build_seconds / 3600))" \
  "$(((repeatmem_build_seconds % 3600) / 60))" \
  "$((repeatmem_build_seconds % 60))" \
  "$repeatmem_build_seconds"
if ((repeatmem_build_status != 0)); then
  echo "RepeatMem build failed with status $repeatmem_build_status." >&2
  exit "$repeatmem_build_status"
fi

# ── 5. Run retrieval, answer generation, and evaluation for each baseline ───────────────
for baseline in "${baseline_list[@]}"; do
  printf '\n[3/6] %s: Run the native baseline\n' "$baseline"
  "$RM_PY" "$RUNNER" run-baseline \
    --baseline "$baseline" \
    --dataset "$DATA" \
    --safe-corpus "$SAFE_CORPUS" \
    --mapping "$MAPPING" \
    --agent-config "$MD_ROOT/config/gpt5_nano/$baseline.yaml" \
    --memorydata-root "$MD_ROOT" \
    --python "$RM_PY" \
    --top-k "$TOP_K" \
    --workers "$WORKERS" \
    --index-manifest "$BASELINE_INDEX_MANIFEST" \
    --output-root "$OUT/baseline/$baseline"

  # Prioritize RepeatMem sessions, then fill remaining slots from baseline results.
  printf '\n[4/6] %s: Augment retrieval with RepeatMem\n' "$baseline"
  "$RM_PY" "$RUNNER" augment \
    --dataset "$DATA" \
    --safe-corpus "$SAFE_CORPUS" \
    --mapping "$MAPPING" \
    --index "$INDEX" \
    --baseline-retrieval "$OUT/baseline/$baseline/retrieval.json" \
    --output-root "$OUT/comparison/$baseline" \
    --top-k "$TOP_K" \
    --selector-model "$SELECTOR_MODEL"

  # Use the same answer model for baseline and baseline + RepeatMem conditions.
  printf '\n[5/6] %s: Generate answers for both conditions\n' "$baseline"
  "$RM_PY" "$RUNNER" answer \
    --dataset "$DATA" \
    --retrieval "$OUT/comparison/$baseline/retrieval.json" \
    --output-root "$OUT/answers/$baseline" \
    --answer-model "$ANSWER_MODEL" \
    --answer-reasoning-effort medium

  printf '\n[6/6] %s: Evaluate answer and retrieval performance\n' "$baseline"
  "$RM_PY" "$RUNNER" evaluate \
    --dataset "$DATA" \
    --answers "$OUT/answers/$baseline/answers.json" \
    --memorydata-root "$MD_ROOT" \
    --output "$OUT/evaluation/$baseline.json"
done

printf '\nRun complete. Comparison results:\n'
for baseline in "${baseline_list[@]}"; do
  printf '  %s/evaluation/%s.json\n' "$OUT" "$baseline"
done
