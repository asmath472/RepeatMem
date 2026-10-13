#!/usr/bin/env bash
# Offline nDCG@10 by compiled query structure. Uses saved rankings and oracles only.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-python3}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
OUTPUT="${OUTPUT_ROOT:-$ARTIFACTS/exp4.4_or_queries}"
BENCHMARKS="${BENCHMARKS:-longmemeval beam membench}"
BASELINES="${BASELINES:-a_mem mem0 lightmem}"

command -v "$PYTHON" >/dev/null 2>&1 || { echo "Python executable not found: $PYTHON" >&2; exit 1; }
read -r -a benchmark_args <<< "$BENCHMARKS"
read -r -a baseline_args <<< "$BASELINES"

PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" \
  "$ROOT/src/experiments/exp4.4_or_queries/main.py" \
  --artifacts-root "$ARTIFACTS" --output-root "$OUTPUT" \
  --benchmarks "${benchmark_args[@]}" --baselines "${baseline_args[@]}"
