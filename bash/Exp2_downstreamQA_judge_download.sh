#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
MODELS="${MODELS:-gpt-5-nano}"
for model in $MODELS; do
  find "$ARTIFACTS/downstreamqa/$model" -type f -name judge-batch.json -print0 |
  while IFS= read -r -d '' batch; do
    id="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["batch_id"])' "$batch")"
    manifest="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest"])' "$batch")"
    "$PYTHON" "$ROOT/src/experiments/exp2_downstreamQA/openAI_batch_judge_download.py" --batch-id "$id" --manifest "$manifest"
  done
done
