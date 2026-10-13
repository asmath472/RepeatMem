#!/usr/bin/env bash
# Run five non-RRF rank-fusion methods for every saved raw comparison artifact.
# Example: RM_PY=/path/to/python bash bash/Exp4.1_different-fusion-alg.sh
# Optional: ALGORITHMS="borda combmnz rbc" TOP_K=10 RBC_PHI=0.8 EVALUATE=1

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-python3}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
ALGORITHMS="${ALGORITHMS:-borda combsum combmnz rbc condorcet}"
TOP_K="${TOP_K:-}"
RBC_PHI="${RBC_PHI:-0.8}"
EVALUATE="${EVALUATE:-1}"

command -v "$PYTHON" >/dev/null 2>&1 || { echo "Python executable not found: $PYTHON" >&2; exit 1; }
[[ "$EVALUATE" =~ ^[01]$ ]] || { echo "EVALUATE must be 0 or 1." >&2; exit 1; }
if [[ -n "$TOP_K" && ! "$TOP_K" =~ ^[1-9][0-9]*$ ]]; then
  echo "TOP_K must be a positive integer when set." >&2
  exit 1
fi

fusion_args=(--algorithms)
# Intentionally split this environment variable into algorithm names.
# shellcheck disable=SC2206
fusion_args+=( $ALGORITHMS )
fusion_args+=(--rbc-phi "$RBC_PHI")
if [[ -n "$TOP_K" ]]; then
  fusion_args+=(--top-k "$TOP_K")
fi

found=0
for benchmark in longmemeval membench beam; do
  for baseline in a_mem mem0 lightmem; do
    while IFS= read -r -d '' raw; do
      found=$((found + 1))
      run_dir="${raw%/comparison/$baseline/retrieval.json}"
      output_dir="$run_dir/fusion-algorithms/$baseline"
      dataset_args=()
      if [[ -f "$run_dir/input/dataset.json" ]]; then
        dataset_args=(--dataset "$run_dir/input/dataset.json")
      fi
      printf '\n[%s / %s] non-RRF fusion: %s\n' "$benchmark" "$baseline" "$raw"
      PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" \
        "$ROOT/src/experiments/exp4.1_different-fusion-alg/different-fusion-alg.py" \
        --raw-retrieval "$raw" \
        --output-dir "$output_dir" \
        "${dataset_args[@]}" \
        "${fusion_args[@]}"

      if [[ "$EVALUATE" == "1" ]]; then
        for algorithm in $ALGORITHMS; do
          retrieval="$output_dir/${algorithm}_retrieval.json"
          evaluation="$output_dir/evaluation/${algorithm}.json"
          printf 'Evaluate %s\n' "$retrieval"
          "$PYTHON" "$ROOT/src/experiments/exp1_retrieval/evaluate.py" \
            --retrieval "$retrieval" \
            --output "$evaluation" \
            --k 1 5 10
        done
      fi
    done < <(find "$ARTIFACTS/$benchmark" -type f -path "*/comparison/$baseline/retrieval.json" -print0 2>/dev/null)
  done
done

if (( found == 0 )); then
  echo "No raw comparison retrieval artifacts found below: $ARTIFACTS" >&2
  exit 1
fi

echo "Completed non-RRF fusion for $found raw retrieval artifact(s)."
