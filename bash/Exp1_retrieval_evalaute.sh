#!/usr/bin/env bash
# Fuse saved raw artifacts, then evaluate native baseline versus RRF fusion.
# Produces Recall, Precision, F1, nDCG, and full-coverage tables for k=1,5,10.

set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-python3}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"

bash "$ROOT/bash/Exp1_retrieval_fusion.sh"

for benchmark in longmemeval membench beam; do
  for baseline in a_mem mem0 lightmem; do
    while IFS= read -r -d '' retrieval; do
      printf '\n[%s / %s] %s\n' "$benchmark" "$baseline" "$retrieval"
      "$PYTHON" "$ROOT/src/experiments/exp1_retrieval/evaluate.py" \
        --retrieval "$retrieval" \
        --output "${retrieval/\/fusion\//\/retrieval-evaluation\/}" \
        --k 1 5 10
    done < <(find "$ARTIFACTS/$benchmark" -type f -path "*/fusion/$baseline/retrieval.json" -print0 2>/dev/null)
  done
done

"$PYTHON" "$ROOT/src/experiments/exp1_retrieval/report.py" \
  --artifacts-root "$ARTIFACTS" \
  --k 1 5 10
