#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
MODELS="${MODELS:-gpt-5-nano}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5-mini}"
submit=()
[[ "${SUBMIT:-0}" == "1" ]] && submit=(--submit)

for model in $MODELS; do
  find "$ARTIFACTS/downstreamqa/$model" -type f -path '*/native/answers.json' -print0 |
  while IFS= read -r -d '' native; do
    base="${native%/native/answers.json}"
    rrf="$base/repeatmem_rrf/answers.json"
    [[ -f "$rrf" ]] || continue
    relative="${base#"$ARTIFACTS/downstreamqa/$model"/}"
    benchmark="${relative%%/*}"
    rest="${relative#*/}"
    baseline="${rest##*/}"
    run="${rest%/$baseline}"
    PYTHONPATH="$ROOT/src" "$PYTHON" "$ROOT/src/experiments/exp2_downstreamQA/openAI_batch_judge_pose.py" --native-answers "$native" --rrf-answers "$rrf" --output-root "$base/judge" --benchmark "$benchmark" --run "$run" --baseline "$baseline" --model "$JUDGE_MODEL" --reasoning-effort minimal "${submit[@]}"
  done
done
