#!/usr/bin/env bash
# Build BM25 indexes and save scored retrieval/evaluation artifacts for all benchmarks.
# Example: TOP_K=30 bash bash/Exp4.2_bm25.sh
# Limit a run with: BENCHMARKS="beam" bash bash/Exp4.2_bm25.sh

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-python3}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
BENCHMARKS="${BENCHMARKS:-longmemeval beam membench}"
TOP_K="${TOP_K:-30}"
BENCHMARK_ROOT="${BENCHMARK_ROOT:-/mnt/disk1/shan/AgentMemoryBench}"
K1="${K1:-1.2}"
B="${B:-0.75}"
FUSE_REPEATMEM="${FUSE_REPEATMEM:-0}"

LONGMEMEVAL_DATA="${LONGMEMEVAL_DATA:-$BENCHMARK_ROOT/LongMemEval/data/longmemeval_s_cleaned.json}"
BEAM_DATA="${BEAM_DATA:-$ARTIFACTS/beam/100K-all/input/dataset.json}"
MEMBENCH_DATA="${MEMBENCH_DATA:-$ARTIFACTS/membench/smoke-aggregative/input/dataset.json}"

command -v "$PYTHON" >/dev/null 2>&1 || { echo "Python executable not found: $PYTHON" >&2; exit 1; }
[[ "$TOP_K" =~ ^[1-9][0-9]*$ ]] || { echo "TOP_K must be a positive integer." >&2; exit 1; }
[[ "$FUSE_REPEATMEM" =~ ^[01]$ ]] || { echo "FUSE_REPEATMEM must be 0 or 1." >&2; exit 1; }

for benchmark in $BENCHMARKS; do
  case "$benchmark" in
    longmemeval)
      dataset="$LONGMEMEVAL_DATA"
      output="$ARTIFACTS/longmemeval/exp4.2_bm25"
      comparison="$ARTIFACTS/longmemeval/comparison/a_mem/retrieval.json"
      ;;
    beam)
      dataset="$BEAM_DATA"
      output="$ARTIFACTS/beam/100K-all/exp4.2_bm25"
      comparison="$ARTIFACTS/beam/100K-all/comparison/a_mem/retrieval.json"
      ;;
    membench)
      dataset="$MEMBENCH_DATA"
      output="$ARTIFACTS/membench/smoke-aggregative/exp4.2_bm25"
      comparison="$ARTIFACTS/membench/smoke-aggregative/comparison/a_mem/retrieval.json"
      ;;
    *)
      echo "Unsupported benchmark: $benchmark (choose longmemeval, beam, membench)" >&2
      exit 1
      ;;
  esac
  [[ -f "$dataset" ]] || { echo "Dataset not found: $dataset" >&2; exit 1; }
  printf '\n[BM25] %s\n  dataset: %s\n  output:  %s\n' "$benchmark" "$dataset" "$output"
  "$PYTHON" "$ROOT/src/experiments/exp4.2_bm25/main.py" \
    --dataset "$dataset" \
    --output-root "$output" \
    --top-k "$TOP_K" \
    --k1 "$K1" \
    --b "$B" \
    --evaluation-k 1 5 10

  if [[ "$FUSE_REPEATMEM" == "1" ]]; then
    [[ -f "$comparison" ]] || { echo "RepeatMem comparison not found: $comparison" >&2; exit 1; }
    fusion_root="$output/rrf-repeatmem"
    PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" \
      "$ROOT/src/experiments/exp4.2_bm25/fuse_rrf.py" \
      --bm25-retrieval "$output/retrieval.json" \
      --repeatmem-comparison "$comparison" \
      --output "$fusion_root/retrieval.json" \
      --top-k "$TOP_K" \
      --rrf-kappa 60
    "$PYTHON" "$ROOT/src/experiments/exp1_retrieval/evaluate.py" \
      --retrieval "$fusion_root/retrieval.json" \
      --output "$fusion_root/evaluation.json" \
      --k 1 5 10
  fi
done
