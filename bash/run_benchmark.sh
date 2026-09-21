#!/usr/bin/env bash
# Normalize MemBench or BEAM, then run the shared six-stage RepeatMem harness.
# Usage: BENCHMARK=membench LIMIT=3 bash bash/run_benchmark.sh
#        BENCHMARK=beam BEAM_SCALE=100K LIMIT=1 bash bash/run_benchmark.sh

set -euo pipefail
trap 'printf "\nExecution failed. Check line %s.\n" "$LINENO" >&2' ERR

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
BENCHMARK="${1:-${BENCHMARK:-}}"
SOURCE_ROOT="${BENCHMARK_ROOT:-/mnt/disk1/shan/AgentMemoryBench}"
LIMIT="${LIMIT:-0}"
REUSE_BASELINE_RESULTS="${REUSE_BASELINE_RESULTS:-1}"

[[ "$LIMIT" =~ ^(0|[1-9][0-9]*)$ ]] || {
  echo 'LIMIT must be a nonnegative integer.' >&2
  exit 1
}
[[ "$REUSE_BASELINE_RESULTS" =~ ^(0|1)$ ]] || {
  echo 'REUSE_BASELINE_RESULTS must be 0 or 1.' >&2
  exit 1
}
[[ -x "$RM_PY" ]] || {
  echo "Python executable is missing or not executable: $RM_PY" >&2
  exit 1
}

case "$BENCHMARK" in
  longmemeval|longmemeval-s)
    REUSE_BASELINE_RESULTS="$REUSE_BASELINE_RESULTS" \
      exec bash "$RM_ROOT/bash/run_longmemeval.sh"
    ;;
  membench)
    TOP_K="${TOP_K:-10}"
    MEMBENCH_AGENT_VIEW="${MEMBENCH_AGENT_VIEW:-FirstAgent}"
    MEMBENCH_SLICE="${MEMBENCH_SLICE:-simple}"
    MEMBENCH_BRANCHES="${MEMBENCH_BRANCHES:-}"
    MEMBENCH_INPUT="${MEMBENCH_INPUT:-$SOURCE_ROOT/Membench/MemData/$MEMBENCH_AGENT_VIEW/$MEMBENCH_SLICE.json}"
    OUT="${OUT:-$RM_ROOT/artifacts/membench/${MEMBENCH_AGENT_VIEW}_${MEMBENCH_SLICE}}"
    NORMALIZED_DATA="${NORMALIZED_DATA:-$OUT/input/dataset.json}"
    normalize=(
      --benchmark membench
      --input "$MEMBENCH_INPUT"
      --output "$NORMALIZED_DATA"
      --agent-view "$MEMBENCH_AGENT_VIEW"
      --slice "$MEMBENCH_SLICE"
      --branches "$MEMBENCH_BRANCHES"
      --limit "$LIMIT"
    )
    ;;
  beam)
    TOP_K="${TOP_K:-30}"
    BEAM_SCALE="${BEAM_SCALE:-1M}"
    BEAM_CONVERSATION_IDS="${BEAM_CONVERSATION_IDS:-}"
    BEAM_INPUT="${BEAM_INPUT:-$SOURCE_ROOT/BEAM}"
    OUT="${OUT:-$RM_ROOT/artifacts/beam/$BEAM_SCALE}"
    NORMALIZED_DATA="${NORMALIZED_DATA:-$OUT/input/dataset.json}"
    normalize=(
      --benchmark beam
      --input "$BEAM_INPUT"
      --output "$NORMALIZED_DATA"
      --beam-scale "$BEAM_SCALE"
      --conversation-ids "$BEAM_CONVERSATION_IDS"
      --limit "$LIMIT"
    )
    ;;
  *)
    echo 'Set BENCHMARK to longmemeval, membench, or beam.' >&2
    exit 1
    ;;
esac

mkdir -p "$(dirname -- "$NORMALIZED_DATA")"
printf 'Normalize benchmark: %s\n' "$BENCHMARK"
PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" -m experiments.prepare_benchmark "${normalize[@]}"

# The adapter already applied LIMIT. An empty manifest makes the baseline
# implementation construct/reuse indexes below this benchmark output tree.
LIMIT=0 \
DATA="$NORMALIZED_DATA" \
OUT="$OUT" \
TOP_K="$TOP_K" \
BASELINE_INDEX_MANIFEST="${BASELINE_INDEX_MANIFEST-}" \
RETRIEVAL_ONLY="${RETRIEVAL_ONLY:-0}" \
REUSE_BASELINE_RESULTS="$REUSE_BASELINE_RESULTS" \
bash "$RM_ROOT/bash/run_longmemeval.sh"
