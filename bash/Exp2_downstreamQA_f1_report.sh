#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
MODELS="${MODELS:-gpt-5-nano}"
for model in $MODELS; do
  "$PYTHON" "$ROOT/src/experiments/exp2_downstreamQA/evaluate_reference_f1.py" --artifacts-root "$ARTIFACTS" --model "$model"
done
