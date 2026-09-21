#!/usr/bin/env bash
# Catalog existing LongMemEval-S indexes or build only the missing native indexes.
#
# Examples:
#   bash bash/build_baseline_indexes.sh catalog
#   DRY_RUN=1 bash bash/build_baseline_indexes.sh build
#   BASELINES='a_mem mem0' WORKERS=4 bash bash/build_baseline_indexes.sh build

set -euo pipefail
trap 'printf "\nExecution failed. Check line %s.\n" "$LINENO" >&2' ERR

# Change EXTERNAL_ROOT after moving AgentMemoryBench and MemoryData together.
# Every path below can also be overridden independently from the environment.
RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_ROOT="${EXTERNAL_ROOT:-/mnt/disk1/shan}"
AMB_ROOT="${AMB_ROOT:-$EXTERNAL_ROOT/AgentMemoryBench}"
MD_ROOT="${MD_ROOT:-$EXTERNAL_ROOT/AgentMemory/MemoryData}"
MD_ARTIFACT_ROOT="${MD_ARTIFACT_ROOT:-$MD_ROOT/results}"
RM_PY="${RM_PY:-$EXTERNAL_ROOT/miniconda3/envs/memory-bench/bin/python}"
DATA="${DATA:-$AMB_ROOT/LongMemEval/data/longmemeval_s_cleaned.json}"
OUT="${OUT:-$RM_ROOT/artifacts/baseline_indexes/longmemeval_s}"

BASELINES="${BASELINES:-a_mem mem0 lightmem}"
CATALOG_BASELINES="${CATALOG_BASELINES:-a_mem mem0 lightmem}"
ACTION="${1:-${ACTION:-catalog}}"
DRY_RUN="${DRY_RUN:-0}"
MAX_BUILDS="${MAX_BUILDS:-0}"
WORKERS="${WORKERS:-4}"
START="${START:-0}"
END="${END:-}"
INDICES="${INDICES:-}"
REBUILD_INCOMPLETE="${REBUILD_INCOMPLETE:-0}"
FORCE="${FORCE:-0}"

RUN_STEM="longmemeval_s_cleaned_chunk4096_modelgpt-5-nano-2025-08-07"
RESULT_NAME="longmemeval_s_cleaned_longmemeval_s_local_in400000_size100_shots0_max_samples500_k5_chunk4096_results.json"

A_MEM_INDEX_ROOT="${A_MEM_INDEX_ROOT:-$MD_ARTIFACT_ROOT/agents/Agentic_memory_a_mem_$RUN_STEM}"
MEM0_INDEX_ROOT="${MEM0_INDEX_ROOT:-$MD_ARTIFACT_ROOT/agents/Structure_rag_mem0_$RUN_STEM}"
LIGHTMEM_INDEX_ROOT="${LIGHTMEM_INDEX_ROOT:-$MD_ARTIFACT_ROOT/agents/Agentic_memory_lightmem_$RUN_STEM}"

A_MEM_RESULT_JSON="${A_MEM_RESULT_JSON:-$MD_ARTIFACT_ROOT/outputs/gpt-5-nano/a_mem/LongMemEval/$RESULT_NAME}"
MEM0_RESULT_JSON="${MEM0_RESULT_JSON:-$MD_ARTIFACT_ROOT/outputs/gpt-5-nano/mem0/LongMemEval/$RESULT_NAME}"
LIGHTMEM_RESULT_JSON="${LIGHTMEM_RESULT_JSON:-$MD_ARTIFACT_ROOT/outputs/gpt-5-nano/lightmem/LongMemEval/$RESULT_NAME}"

RUNNER="$RM_ROOT/src/experiments/build_baseline_indexes.py"
RUNNER_MODULE="experiments.build_baseline_indexes"
MANIFEST="$OUT/manifest.json"

[[ "$ACTION" == "catalog" || "$ACTION" == "build" ]] || {
  echo 'Action must be catalog or build.' >&2
  exit 1
}
[[ "$DRY_RUN" == "0" || "$DRY_RUN" == "1" ]] || { echo 'DRY_RUN must be 0 or 1.' >&2; exit 1; }
[[ "$MAX_BUILDS" =~ ^[0-9]+$ ]] || { echo 'MAX_BUILDS must be a nonnegative integer.' >&2; exit 1; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'WORKERS must be a positive integer.' >&2; exit 1; }
[[ "$START" =~ ^[0-9]+$ ]] || { echo 'START must be a nonnegative integer.' >&2; exit 1; }
[[ -z "$END" || "$END" =~ ^[0-9]+$ ]] || { echo 'END must be empty or a nonnegative integer.' >&2; exit 1; }
[[ -x "$RM_PY" ]] || { echo "Python is missing or not executable: $RM_PY" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "Dataset not found: $DATA" >&2; exit 1; }
[[ -f "$RUNNER" ]] || { echo "Runner not found: $RUNNER" >&2; exit 1; }

read -r -a baseline_list <<< "$BASELINES"
read -r -a catalog_baseline_list <<< "$CATALOG_BASELINES"
[[ ${#baseline_list[@]} -gt 0 ]] || { echo 'BASELINES cannot be empty.' >&2; exit 1; }
[[ ${#catalog_baseline_list[@]} -gt 0 ]] || { echo 'CATALOG_BASELINES cannot be empty.' >&2; exit 1; }

index_root_for() {
  case "$1" in
    a_mem) printf '%s\n' "$A_MEM_INDEX_ROOT" ;;
    mem0) printf '%s\n' "$MEM0_INDEX_ROOT" ;;
    lightmem) printf '%s\n' "$LIGHTMEM_INDEX_ROOT" ;;
    *) echo "Unsupported baseline: $1" >&2; return 1 ;;
  esac
}

result_json_for() {
  case "$1" in
    a_mem) printf '%s\n' "$A_MEM_RESULT_JSON" ;;
    mem0) printf '%s\n' "$MEM0_RESULT_JSON" ;;
    lightmem) printf '%s\n' "$LIGHTMEM_RESULT_JSON" ;;
    *) echo "Unsupported baseline: $1" >&2; return 1 ;;
  esac
}

mkdir -p "$OUT"
printf 'Action: %s\nWorkers: %s\nDataset: %s\nMemoryData: %s\nArtifact root: %s\nOutput: %s\n' \
  "$ACTION" "$WORKERS" "$DATA" "$MD_ROOT" "$MD_ARTIFACT_ROOT" "$OUT"

if [[ "$ACTION" == "build" ]]; then
  [[ -f "$MD_ROOT/utils/initialization.py" ]] || {
    echo "MemoryData checkout not found: $MD_ROOT" >&2
    exit 1
  }
  if [[ "$DRY_RUN" == "0" && -z "${OPENAI_API_KEY:-}" ]]; then
    echo 'Set OPENAI_API_KEY before building native indexes.' >&2
    exit 1
  fi

  for baseline in "${baseline_list[@]}"; do
    result_json="$(result_json_for "$baseline")"
    [[ -f "$result_json" ]] || { echo "Result JSON not found: $result_json" >&2; exit 1; }
    options=(
      --baseline "$baseline"
      --dataset "$DATA"
      --memorydata-root "$MD_ROOT"
      --artifact-root "$MD_ARTIFACT_ROOT"
      --result-json "$result_json"
      --report "$OUT/build-$baseline.json"
      --start "$START"
      --max-builds "$MAX_BUILDS"
      --workers "$WORKERS"
    )
    [[ -z "$END" ]] || options+=(--end "$END")
    [[ -z "$INDICES" ]] || options+=(--indices "$INDICES")
    [[ "$DRY_RUN" == "0" ]] || options+=(--dry-run)
    [[ "$REBUILD_INCOMPLETE" == "0" ]] || options+=(--rebuild-incomplete)
    [[ "$FORCE" == "0" ]] || options+=(--force)
    PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" build "${options[@]}"
  done
fi

catalog_options=(--dataset "$DATA" --output "$MANIFEST")
for baseline in "${catalog_baseline_list[@]}"; do
  index_root="$(index_root_for "$baseline")"
  result_json="$(result_json_for "$baseline")"
  catalog_options+=(--index-root "$baseline=$index_root")
  [[ ! -f "$result_json" ]] || catalog_options+=(--result-json "$baseline=$result_json")
done
PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m "$RUNNER_MODULE" catalog "${catalog_options[@]}"
