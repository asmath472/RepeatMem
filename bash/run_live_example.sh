#!/usr/bin/env bash
# Run a three-document example adapted from LongMemEval case 5a4f22c0.
# NER key caches are ignored by default so this demonstrates real API calls.
# Set USE_CACHE=1 to reuse valid NER key responses from a previous run.

set -euo pipefail
trap 'printf "\nExecution failed. Check line %s.\n" "$LINENO" >&2' ERR

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
INPUT="${INPUT:-$RM_ROOT/data/repeatmem_live_example/input.json}"
OUT="${OUT:-$RM_ROOT/artifacts/longmemeval_ner_example}"
KEY_GENERATOR_MODEL="${KEY_GENERATOR_MODEL:-${OPENIE_MODEL:-gpt-5-mini}}"
SELECTOR_MODEL="${SELECTOR_MODEL:-gpt-5-mini}"
USE_CACHE="${USE_CACHE:-0}"

[[ -n "${OPENAI_API_KEY:-}" ]] || {
  echo 'Set OPENAI_API_KEY before running this live example.' >&2
  exit 1
}
[[ -x "$RM_PY" ]] || { echo "Python executable not found: $RM_PY" >&2; exit 1; }
[[ -f "$INPUT" ]] || { echo "Example input not found: $INPUT" >&2; exit 1; }

options=()
if [[ "$USE_CACHE" != "1" ]]; then
  options+=(--force)
fi

PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" \
  "$RM_ROOT/src/examples/run_live_example.py" \
  --input "$INPUT" \
  --output-root "$OUT" \
  --key-generator-model "$KEY_GENERATOR_MODEL" \
  --selector-model "$SELECTOR_MODEL" \
  "${options[@]}"
