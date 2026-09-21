#!/usr/bin/env bash
# Download every submitted downstream-QA Batch recorded by batch.json.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Match the pose script: this environment includes the OpenAI Python SDK.
PYTHON="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
MODELS="${MODELS:-gpt-5-nano}"

[[ -x "$PYTHON" ]] || { echo "Python executable not found: $PYTHON" >&2; exit 1; }

for model in $MODELS; do
  find "$ARTIFACTS/downstreamqa/$model" -type f -name batch.json -print0 2>/dev/null |
  while IFS= read -r -d '' batch_file; do
    batch_id="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["batch_id"])' "$batch_file")"
    manifest="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest"])' "$batch_file")"
    printf '\nDownload Batch %s (%s)\n' "$batch_id" "$model"
    "$PYTHON" "$ROOT/src/experiments/exp2_downstreamQA/openAI_batch_request_download.py" \
      --batch-id "$batch_id" \
      --manifest "$manifest"
  done
done

bash "$ROOT/bash/Exp2_downstreamQA_f1_report.sh"
