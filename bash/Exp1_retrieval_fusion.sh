#!/usr/bin/env bash
# Fuse every saved raw comparison artifact with equal-weight RRF (kappa = 60).

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-python3}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"

for benchmark in longmemeval membench beam; do
  for baseline in a_mem mem0 lightmem; do
    while IFS= read -r -d '' raw; do
      output="${raw/\/comparison\//\/fusion\/}"
      printf '\nFuse %s / %s\n' "$benchmark" "$baseline"
      PYTHONPATH="$ROOT/src" "$PYTHON" "$ROOT/src/experiments/exp1_retrieval/fuse.py" \
        --raw-retrieval "$raw" \
        --output "$output" \
        --rrf-kappa 60
    done < <(find "$ARTIFACTS/$benchmark" -type f -path "*/comparison/$baseline/retrieval.json" -print0 2>/dev/null)
  done
done
