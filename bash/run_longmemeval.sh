#!/usr/bin/env bash
# RepeatMem: prepare -> build index -> baseline -> augment -> answer -> evaluate
# Set RETRIEVAL_ONLY=1 to stop after the augmentation retrieval artifact.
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
# Retrieval only (no answer generation or judge calls):
#   RETRIEVAL_ONLY=1 TOP_K=20 bash bash/run_longmemeval.sh
# vLLM for RepeatMem construction and query-program generation:
#   LLM_PROVIDER=vllm LLM_BASE_URL=http://localhost:8000/v1 \
#   LLM_API_KEY_ENV=VLLM_API_KEY VLLM_API_KEY=token \
#   KEY_GENERATOR_MODEL=Qwen/Qwen3-8B SELECTOR_MODEL=Qwen/Qwen3-8B \
#   RETRIEVAL_ONLY=1 REUSE_BASELINE_RESULTS=1 bash bash/run_longmemeval.sh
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
# Set BASELINE_INDEX_MANIFEST='' to let each native baseline build/reuse its
# own indexes. LongMemEval keeps the existing catalog as its default.
BASELINE_INDEX_MANIFEST="${BASELINE_INDEX_MANIFEST-$RM_ROOT/artifacts/baseline_indexes/longmemeval_s/manifest.json}"

LIMIT="${LIMIT:-3}"                 # Number of questions; 0 selects the full dataset
BASELINES="${BASELINES:-mem0}"       # Space-separated choices: a_mem, mem0, lightmem
TOP_K="${TOP_K:-30}"               # Native retrieval depth (LongMemEval/BEAM)
FINAL_TOP_K="${FINAL_TOP_K:-10}"   # Fused output cutoff before matched-budget cap
RRF_KAPPA="${RRF_KAPPA:-60}"       # Equal-weight RRF constant
WORKERS="${WORKERS:-12}"            # RepeatMem build and baseline inference workers
RETRIEVAL_ONLY="${RETRIEVAL_ONLY:-0}" # 1 stops after baseline + RepeatMem retrieval
REUSE_BASELINE_RESULTS="${REUSE_BASELINE_RESULTS:-0}" # 1 reuses compatible retrieval.json
SELECTION_REPLAY="${SELECTION_REPLAY:-}" # Optional read-only expression mapping
SELECTION_CACHE="${SELECTION_CACHE:-}"   # Default resolved below: OUT/selection-cache.json
REFRESH_SELECTION_CACHE="${REFRESH_SELECTION_CACHE:-0}"

KEY_GENERATOR_MODEL="${KEY_GENERATOR_MODEL:-${EXTRACTOR_MODEL:-gpt-5-mini}}"
SELECTOR_MODEL="${SELECTOR_MODEL:-gpt-5-mini}"
SELECTOR_VALIDATION_RETRIES="${SELECTOR_VALIDATION_RETRIES:-1}"
ANSWER_MODEL="${ANSWER_MODEL:-gpt-5-mini}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1-mini}"
# Override these independently when native baselines use an OpenAI-compatible
# open-weight model service (for example, vLLM).
A_MEM_AGENT_CONFIG="${A_MEM_AGENT_CONFIG:-$MD_ROOT/config/gpt5_nano/a_mem.yaml}"
MEM0_AGENT_CONFIG="${MEM0_AGENT_CONFIG:-$MD_ROOT/config/gpt5_nano/mem0.yaml}"
LIGHTMEM_AGENT_CONFIG="${LIGHTMEM_AGENT_CONFIG:-$MD_ROOT/config/gpt5_nano/lightmem.yaml}"
LLM_PROVIDER="${LLM_PROVIDER:-openai}"
LLM_BASE_URL="${LLM_BASE_URL:-}"
LLM_API_KEY_ENV="${LLM_API_KEY_ENV:-OPENAI_API_KEY}"

# Use separate default output directories for smoke and full runs.
if [[ "$LIMIT" == "0" ]]; then
  OUT="${OUT:-$RM_ROOT/artifacts/longmemeval}"
else
  OUT="${OUT:-$RM_ROOT/artifacts/smoke$LIMIT}"
fi

# ── 2. Preflight checks ───────────────────────────────────────────
[[ "$LIMIT" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'LIMIT must be a nonnegative integer.' >&2; exit 1; }
[[ "$TOP_K" =~ ^[1-9][0-9]*$ ]] || { echo 'TOP_K must be positive.' >&2; exit 1; }
[[ "$FINAL_TOP_K" =~ ^[1-9][0-9]*$ ]] || { echo 'FINAL_TOP_K must be positive.' >&2; exit 1; }
((FINAL_TOP_K <= TOP_K)) || { echo 'FINAL_TOP_K must not exceed TOP_K.' >&2; exit 1; }
[[ "$RETRIEVAL_ONLY" =~ ^(0|1)$ ]] || { echo 'RETRIEVAL_ONLY must be 0 or 1.' >&2; exit 1; }
[[ "$REUSE_BASELINE_RESULTS" =~ ^(0|1)$ ]] || { echo 'REUSE_BASELINE_RESULTS must be 0 or 1.' >&2; exit 1; }
[[ "$REFRESH_SELECTION_CACHE" =~ ^(0|1)$ ]] || { echo 'REFRESH_SELECTION_CACHE must be 0 or 1.' >&2; exit 1; }
case "$LLM_PROVIDER" in
  openai|vllm) ;;
  *) echo 'LLM_PROVIDER must be openai or vllm.' >&2; exit 1 ;;
esac
[[ -n "${!LLM_API_KEY_ENV:-}" ]] || {
  echo "Set $LLM_API_KEY_ENV before running this script." >&2
  exit 1
}
if [[ "$LLM_PROVIDER" == "vllm" && -z "$LLM_BASE_URL" ]]; then
  echo 'Set LLM_BASE_URL to the vLLM OpenAI-compatible endpoint (for example, http://localhost:8000/v1).' >&2
  exit 1
fi
[[ -x "$RM_PY" ]] || { echo "Python executable is missing or not executable: $RM_PY" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "Dataset file not found: $DATA" >&2; exit 1; }
[[ -f "$MD_ROOT/main.py" ]] || { echo "MemoryData main.py not found: $MD_ROOT" >&2; exit 1; }
if [[ -n "$BASELINE_INDEX_MANIFEST" && ! -f "$BASELINE_INDEX_MANIFEST" ]]; then
  echo "Baseline index manifest not found: $BASELINE_INDEX_MANIFEST" >&2
  exit 1
fi
if [[ -n "$SELECTION_REPLAY" && ! -f "$SELECTION_REPLAY" ]]; then
  echo "Selection replay file not found: $SELECTION_REPLAY" >&2
  exit 1
fi

read -r -a baseline_list <<< "$BASELINES"
[[ ${#baseline_list[@]} -gt 0 ]] || { echo 'Specify at least one baseline.' >&2; exit 1; }
for baseline in "${baseline_list[@]}"; do
  case "$baseline" in
    a_mem) baseline_config="$A_MEM_AGENT_CONFIG" ;;
    mem0) baseline_config="$MEM0_AGENT_CONFIG" ;;
    lightmem) baseline_config="$LIGHTMEM_AGENT_CONFIG" ;;
    *) echo "Unsupported baseline: $baseline" >&2; exit 1 ;;
  esac
  [[ -f "$baseline_config" ]] || {
    echo "Baseline configuration file not found: $baseline_config" >&2
    exit 1
  }
done

# Resolve relative output paths against the current working directory.
OUT="$("$RM_PY" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$OUT")"
if [[ -z "$SELECTION_CACHE" ]]; then
  SELECTION_CACHE="$OUT/selection-cache.json"
else
  SELECTION_CACHE="$("$RM_PY" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$SELECTION_CACHE")"
fi
SAFE_CORPUS="$OUT/prepared/safe-corpus.json"
MAPPING="$OUT/prepared/mapping.json"
INDEX="$OUT/repeatmem-index.json"
RUNNER="$RM_ROOT/src/experiments/run_longmemeval.py"
RUNNER_MODULE="experiments.run_longmemeval"

printf 'Questions: %s (0 = full dataset)\nbaseline: %s\nOutput directory: %s\n' "$LIMIT" "$BASELINES" "$OUT"
if [[ "$RETRIEVAL_ONLY" == "1" ]]; then
  printf 'Mode: retrieval only (answer generation and evaluation disabled)\n'
fi

# ── 3. Prepare the construction corpus and source ID mapping ───────────────────────
# Exclude questions and answers from construction inputs shared by later stages.
prepare_options=()
baseline_index_options=()
baseline_cache_options=()
model_connection_options=(--llm-provider "$LLM_PROVIDER" --api-key-env "$LLM_API_KEY_ENV")
if [[ -n "$LLM_BASE_URL" ]]; then
  model_connection_options+=(--base-url "$LLM_BASE_URL")
fi
if [[ "$LIMIT" != "0" ]]; then
  prepare_options+=(--limit "$LIMIT")
fi
if [[ -n "$BASELINE_INDEX_MANIFEST" ]]; then
  baseline_index_options+=(--index-manifest "$BASELINE_INDEX_MANIFEST")
fi
if [[ "$REUSE_BASELINE_RESULTS" == "1" ]]; then
  baseline_cache_options+=(--reuse-result)
fi

printf '\n[1/6] Prepare data\n'
PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" prepare \
  --dataset "$DATA" \
  --safe-corpus "$SAFE_CORPUS" \
  --mapping "$MAPPING" \
  --manifest "$OUT/prepared/manifest.json" \
  "${prepare_options[@]}"

# ── 4. Build the RepeatMem index shared across baselines ────────────────
printf '\n[2/6] Build the RepeatMem index\n'
repeatmem_build_started=$SECONDS
repeatmem_build_status=0
PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" build-index \
  --safe-corpus "$SAFE_CORPUS" \
  --artifact-root "$OUT/index-build" \
  --output-index "$INDEX" \
  --key-generator-model "$KEY_GENERATOR_MODEL" \
  --workers "$WORKERS" \
  "${model_connection_options[@]}" || repeatmem_build_status=$?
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
# Selection is baseline-independent. Use one persistent cache across baselines
# and across restarts. Query selection is independent of the native ranking.
selection_options=()
if [[ -n "$SELECTION_REPLAY" ]]; then
  selection_options+=(--selection-replay "$SELECTION_REPLAY")
else
  selection_options+=(--selection-cache "$SELECTION_CACHE")
  if [[ "$REFRESH_SELECTION_CACHE" == "1" ]]; then
    selection_options+=(--refresh-selection-cache)
  fi
fi
for baseline in "${baseline_list[@]}"; do
  case "$baseline" in
    a_mem) baseline_config="$A_MEM_AGENT_CONFIG" ;;
    mem0) baseline_config="$MEM0_AGENT_CONFIG" ;;
    lightmem) baseline_config="$LIGHTMEM_AGENT_CONFIG" ;;
  esac
  printf '\n[3/6] %s: Run the native baseline\n' "$baseline"
  PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" run-baseline \
    --baseline "$baseline" \
    --dataset "$DATA" \
    --safe-corpus "$SAFE_CORPUS" \
    --mapping "$MAPPING" \
    --agent-config "$baseline_config" \
    --memorydata-root "$MD_ROOT" \
    --python "$RM_PY" \
    --top-k "$TOP_K" \
    --workers "$WORKERS" \
    "${baseline_index_options[@]}" \
    "${baseline_cache_options[@]}" \
    --output-root "$OUT/baseline/$baseline"

  # Fuse the full native and RepeatMem rankings before applying the final cutoff.
  printf '\n[4/6] %s: Augment retrieval with RepeatMem\n' "$baseline"
  PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" augment \
    --dataset "$DATA" \
    --safe-corpus "$SAFE_CORPUS" \
    --mapping "$MAPPING" \
    --index "$INDEX" \
    --baseline-retrieval "$OUT/baseline/$baseline/retrieval.json" \
    --output-root "$OUT/comparison/$baseline" \
    --top-k "$FINAL_TOP_K" \
    --rrf-kappa "$RRF_KAPPA" \
    --selector-model "$SELECTOR_MODEL" \
    --selector-validation-retries "$SELECTOR_VALIDATION_RETRIES" \
    "${selection_options[@]}" \
    "${model_connection_options[@]}"

  if [[ -z "$SELECTION_REPLAY" && "$REFRESH_SELECTION_CACHE" == "1" ]]; then
    # Refresh once. Later baselines in this run must consume the newly written
    # shared cache instead of regenerating the same selections.
    selection_options=(--selection-cache "$SELECTION_CACHE")
  fi

  if [[ "$RETRIEVAL_ONLY" == "1" ]]; then
    continue
  fi

  # Use the same answer model for baseline and baseline + RepeatMem conditions.
  printf '\n[5/6] %s: Generate answers for both conditions\n' "$baseline"
  PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" answer \
    --dataset "$DATA" \
    --retrieval "$OUT/comparison/$baseline/retrieval.json" \
    --output-root "$OUT/answers/$baseline" \
    --answer-model "$ANSWER_MODEL" \
    --answer-reasoning-effort medium \
    "${model_connection_options[@]}"

  printf '\n[6/6] %s: Evaluate answer and retrieval performance\n' "$baseline"
  PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" evaluate \
    --dataset "$DATA" \
    --answers "$OUT/answers/$baseline/answers.json" \
    --memorydata-root "$MD_ROOT" \
    --judge-model "$JUDGE_MODEL" \
    "${model_connection_options[@]}" \
    --output "$OUT/evaluation/$baseline.json"
done

if [[ "$RETRIEVAL_ONLY" == "1" ]]; then
  printf '\nRetrieval-only run complete. Retrieval artifacts:\n'
  for baseline in "${baseline_list[@]}"; do
    printf '  baseline:  %s/baseline/%s/retrieval.json\n' "$OUT" "$baseline"
    printf '  RepeatMem: %s/comparison/%s/retrieval.json\n' "$OUT" "$baseline"
  done
else
  printf '\nRun complete. Comparison results:\n'
  for baseline in "${baseline_list[@]}"; do
    printf '  %s/evaluation/%s.json\n' "$OUT" "$baseline"
  done
fi
