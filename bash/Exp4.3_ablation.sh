#!/usr/bin/env bash
# One-click offline RepeatMem ablations over saved benchmark runs.
# Optional: BENCHMARKS="beam" LIMIT=20 bash bash/Exp4.3_ablation.sh
# Optional: BASELINES="a_mem lightmem" bash bash/Exp4.3_ablation.sh
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
PYTHON="${RM_PY:-python3}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
OUTPUT="${OUTPUT_ROOT:-$ARTIFACTS/exp4.3_ablation}"
BENCHMARKS="${BENCHMARKS:-longmemeval beam membench}"
BASELINES="${BASELINES:-a_mem mem0 lightmem}"
LIMIT="${LIMIT:-0}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "Python executable not found: $PYTHON" >&2; exit 1; }
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "LIMIT must be a non-negative integer." >&2; exit 1; }
for benchmark in $BENCHMARKS; do
  case "$benchmark" in
    longmemeval) benchmark_root="$ARTIFACTS/longmemeval" ;;
    beam) benchmark_root="$ARTIFACTS/beam/100K-all" ;;
    membench) benchmark_root="$ARTIFACTS/membench/smoke-aggregative" ;;
    *) echo "Unsupported benchmark: $benchmark" >&2; exit 1 ;;
  esac
  for baseline in $BASELINES; do
    for variant_dir in comparison-truth-distance-idf comparison-truth-distance; do
      input="$benchmark_root/$variant_dir/$baseline/retrieval.json"
      [[ -f "$input" ]] || { echo "Required saved retrieval is missing: $input" >&2; echo "Run the main retrieval experiment first." >&2; exit 1; }
    done
  done
done
read -r -a benchmark_args <<< "$BENCHMARKS"
read -r -a baseline_args <<< "$BASELINES"
limit_args=()
if [[ "$LIMIT" != "0" ]]; then limit_args=(--limit "$LIMIT"); fi
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" "$ROOT/src/experiments/exp4.3_ablation/main.py" --artifacts-root "$ARTIFACTS" --output-root "$OUTPUT" --benchmarks "${benchmark_args[@]}" --baselines "${baseline_args[@]}" "${limit_args[@]}"
