#!/usr/bin/env bash
# Create Batch JSONL files for all retrieval conditions and each model in MODELS.
# Example: MODELS='gpt-5-nano gpt-5-mini' SUBMIT=1 bash bash/Exp2_downstreamQA_batch_pose.sh
# Set SUBMIT=1 only when the files have been reviewed and should be uploaded.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# The repository venv intentionally has no OpenAI SDK.  Use the benchmark
# environment by default so SUBMIT=1 can upload and create Batches.
PYTHON="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
ARTIFACTS="${ARTIFACT_ROOT:-$ROOT/artifacts}"
MODELS="${MODELS:-gpt-5-nano}"

[[ -x "$PYTHON" ]] || { echo "Python executable not found: $PYTHON" >&2; exit 1; }

submit=()
if [[ "${SUBMIT:-0}" == "1" ]]; then
  submit=(--submit)
fi

for model in $MODELS; do
  [[ "$model" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Unsafe model directory name: $model" >&2; exit 1; }
  for benchmark in longmemeval beam membench; do
    for baseline in a_mem mem0 lightmem; do
      while IFS= read -r -d '' fusion; do
        run_path="${fusion#"$ARTIFACTS/$benchmark"/}"
        if [[ "$run_path" == "fusion/$baseline/retrieval.json" ]]; then
          run_path="default"
        else
          run_path="${run_path%/fusion/$baseline/retrieval.json}"
        fi
        printf '\nCreate Batch JSONL: %s / %s / %s / %s\n' "$model" "$benchmark" "$run_path" "$baseline"
        PYTHONPATH="$ROOT/src" "$PYTHON" "$ROOT/src/experiments/exp2_downstreamQA/openAI_batch_request_pose.py" \
          --fusion-retrieval "$fusion" \
          --output-root "$ARTIFACTS/downstreamqa/$model/$benchmark/$run_path/$baseline" \
          --benchmark "$benchmark" \
          --run "$run_path" \
          --model "$model" \
          --context-top-k 5 \
          --max-completion-tokens 1024 \
          --reasoning-effort minimal \
          "${submit[@]}"
      done < <(find "$ARTIFACTS/$benchmark" -type f -path "*/fusion/$baseline/retrieval.json" -print0 2>/dev/null)
    done
  done
done
