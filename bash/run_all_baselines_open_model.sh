#!/usr/bin/env bash
# Run LightMem, LLM Full-Scan, A-Mem, and Mem0 on LongMemEval-S, BEAM-100K,
# and MemBench. Failed stages are recorded and the remaining stages continue.
# Each invocation gets a new artifact directory. RETRIEVAL_ONLY=1 measures
# retrieval without the paired answer and judge stages.
# Full-Scan examines each user-only session for every selected query. Its queries
# and document judgments run sequentially by default (FULL_SCAN_WORKERS=1).
#
# Example (local vLLM endpoints that accept a placeholder bearer token):
#   WORKLOAD_API_KEY=token bash bash/run_all_baselines_open_model.sh
# Use RETRIEVAL_ONLY=0 to also generate answers and evaluate them.
# Set RUN_FULL_SCAN=0 to skip the Full-Scan baseline.

set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
MD_ROOT="${MD_ROOT:-/mnt/disk1/shan/AgentMemory/MemoryData}"
BENCHMARK_ROOT="${BENCHMARK_ROOT:-/mnt/disk1/shan/AgentMemoryBench}"
CONFIG_ROOT="${CONFIG_ROOT:-$RM_ROOT/artifacts/workload-analysis-test-set/configs}"
OPEN_MODEL="${OPEN_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-m3}"
EMBEDDING_DIMS="${EMBEDDING_DIMS:-1024}"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-http://localhost:8001/v1}"
LLM_API_KEY_ENV="${LLM_API_KEY_ENV:-VLLM_API_KEY}"
BENCHMARKS="${BENCHMARKS:-longmemeval}"
BASELINES="${BASELINES:-lightmem a_mem mem0}"
WORKERS="${WORKERS:-1}"
TOP_K="${TOP_K:-10}"
FINAL_TOP_K="${FINAL_TOP_K:-10}"
RETRIEVAL_ONLY="${RETRIEVAL_ONLY:-1}"
# RUN_FULL_SCAN="${RUN_FULL_SCAN:-1}"
RUN_FULL_SCAN="${RUN_FULL_SCAN:-0}"
FULL_SCAN_WORKERS="${FULL_SCAN_WORKERS:-1}"
FULL_SCAN_MODEL="${FULL_SCAN_MODEL:-$OPEN_MODEL}"
FULL_SCAN_REASONING_EFFORT="${FULL_SCAN_REASONING_EFFORT:-minimal}"
FULL_SCAN_MAX_COMPLETION_TOKENS="${FULL_SCAN_MAX_COMPLETION_TOKENS:-256}"
RESUME="${RESUME:-0}"
FULL_SCAN_REUSE_RESULT="${FULL_SCAN_REUSE_RESULT:-$RESUME}"
LIMIT="${LIMIT:-0}"
WAIT_FOR_PID="${WAIT_FOR_PID:-}"
LONGMEMEVAL_DATA="${LONGMEMEVAL_DATA:-$BENCHMARK_ROOT/LongMemEval/data/longmemeval_s_cleaned.json}"
BEAM_INPUT="${BEAM_INPUT:-$BENCHMARK_ROOT/BEAM}"
MEMBENCH_AGENT_VIEW="${MEMBENCH_AGENT_VIEW:-FirstAgent}"
MEMBENCH_SLICE="${MEMBENCH_SLICE:-aggregative}"
MEMBENCH_BRANCHES="${MEMBENCH_BRANCHES:-roles}"
MEMBENCH_INPUT="${MEMBENCH_INPUT:-$BENCHMARK_ROOT/Membench/MemData/$MEMBENCH_AGENT_VIEW/$MEMBENCH_SLICE.json}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ROOT="${RUN_ROOT:-$RM_ROOT/artifacts/open-model-all-baselines/$RUN_ID}"

[[ -x "$RM_PY" ]] || { echo "Python executable is unavailable: $RM_PY" >&2; exit 1; }
[[ -f "$MD_ROOT/main.py" ]] || { echo "MemoryData is unavailable: $MD_ROOT" >&2; exit 1; }
for method in a_mem mem0 lightmem; do
  [[ -f "$CONFIG_ROOT/${method}_vllm_bge_m3.yaml" ]] || {
    echo "Open-model config is unavailable: $CONFIG_ROOT/${method}_vllm_bge_m3.yaml" >&2
    exit 1
  }
done
[[ "$RESUME" =~ ^(0|1)$ ]] || { echo 'RESUME must be 0 or 1.' >&2; exit 1; }
[[ "$RETRIEVAL_ONLY" =~ ^(0|1)$ ]] || { echo 'RETRIEVAL_ONLY must be 0 or 1.' >&2; exit 1; }
[[ "$RUN_FULL_SCAN" =~ ^(0|1)$ ]] || { echo 'RUN_FULL_SCAN must be 0 or 1.' >&2; exit 1; }
[[ "$FULL_SCAN_REUSE_RESULT" =~ ^(0|1)$ ]] || { echo 'FULL_SCAN_REUSE_RESULT must be 0 or 1.' >&2; exit 1; }
[[ "$LIMIT" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'LIMIT must be nonnegative.' >&2; exit 1; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'WORKERS must be positive.' >&2; exit 1; }
[[ "$FULL_SCAN_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'FULL_SCAN_WORKERS must be positive.' >&2; exit 1; }
[[ "$FULL_SCAN_MAX_COMPLETION_TOKENS" =~ ^[1-9][0-9]*$ ]] || {
  echo 'FULL_SCAN_MAX_COMPLETION_TOKENS must be positive.' >&2; exit 1;
}
[[ "$TOP_K" =~ ^[1-9][0-9]*$ && "$FINAL_TOP_K" =~ ^[1-9][0-9]*$ ]] || {
  echo 'TOP_K and FINAL_TOP_K must be positive.' >&2
  exit 1
}
((FINAL_TOP_K <= TOP_K)) || { echo 'FINAL_TOP_K must not exceed TOP_K.' >&2; exit 1; }
[[ "$EMBEDDING_DIMS" =~ ^[1-9][0-9]*$ ]] || { echo 'EMBEDDING_DIMS must be positive.' >&2; exit 1; }
if [[ -n "$WAIT_FOR_PID" && ! "$WAIT_FOR_PID" =~ ^[1-9][0-9]*$ ]]; then
  echo 'WAIT_FOR_PID must be a process ID.' >&2
  exit 1
fi
read -r -a benchmark_list <<< "$BENCHMARKS"
read -r -a baseline_list <<< "$BASELINES"
[[ ${#benchmark_list[@]} -gt 0 && ${#baseline_list[@]} -gt 0 ]] || {
  echo 'Specify at least one benchmark and baseline.' >&2
  exit 1
}
for benchmark in "${benchmark_list[@]}"; do
  case "$benchmark" in
    longmemeval) [[ -f "$LONGMEMEVAL_DATA" ]] || { echo "LongMemEval-S dataset is unavailable: $LONGMEMEVAL_DATA" >&2; exit 1; } ;;
    beam) [[ -d "$BEAM_INPUT" ]] || { echo "BEAM source is unavailable: $BEAM_INPUT" >&2; exit 1; } ;;
    membench) [[ -f "$MEMBENCH_INPUT" ]] || { echo "MemBench dataset is unavailable: $MEMBENCH_INPUT" >&2; exit 1; } ;;
    *) echo "Unsupported benchmark: $benchmark" >&2; exit 1 ;;
  esac
done
for baseline in "${baseline_list[@]}"; do
  case "$baseline" in a_mem|mem0|lightmem) ;; *) echo "Unsupported baseline: $baseline" >&2; exit 1 ;; esac
done
stage_list=()
full_scan_added=0
for baseline in "${baseline_list[@]}"; do
  stage_list+=("$baseline")
  if [[ "$baseline" == lightmem && "$RUN_FULL_SCAN" == 1 ]]; then
    stage_list+=(full_scan)
    full_scan_added=1
  fi
done
if [[ "$RUN_FULL_SCAN" == 1 && "$full_scan_added" == 0 ]]; then
  stage_list=(full_scan "${stage_list[@]}")
fi

if [[ -z "${WORKLOAD_API_KEY:-}" ]]; then
  [[ -n "${!LLM_API_KEY_ENV:-}" ]] || {
    echo "Set WORKLOAD_API_KEY or $LLM_API_KEY_ENV before running." >&2
    exit 1
  }
  WORKLOAD_API_KEY="${!LLM_API_KEY_ENV}"
fi
export WORKLOAD_API_KEY
export WORKLOAD_LLM_BASE_URL="$LLM_BASE_URL"
export WORKLOAD_EMBEDDING_BASE_URL="$EMBEDDING_BASE_URL"
export OPENAI_API_KEY="$WORKLOAD_API_KEY"
export OPENAI_BASE_URL="$LLM_BASE_URL"
export LLM_PROVIDER=vllm
export LLM_BASE_URL LLM_API_KEY_ENV=WORKLOAD_API_KEY
export KEY_GENERATOR_MODEL="$OPEN_MODEL" SELECTOR_MODEL="$OPEN_MODEL"
export ANSWER_MODEL="$OPEN_MODEL" JUDGE_MODEL="$OPEN_MODEL"
export RM_PY MD_ROOT BASELINES WORKERS TOP_K FINAL_TOP_K RETRIEVAL_ONLY
export BENCHMARKS LONGMEMEVAL_DATA EMBEDDING_MODEL EMBEDDING_DIMS
export BASELINE_INDEX_MANIFEST=''
export LIMIT
export MEMBENCH_AGENT_VIEW MEMBENCH_SLICE MEMBENCH_BRANCHES MEMBENCH_INPUT
export BEAM_INPUT

RUN_ROOT="$("$RM_PY" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$RUN_ROOT")"
if [[ -e "$RUN_ROOT" && "$RESUME" != 1 ]]; then
  echo "Run directory already exists: $RUN_ROOT (set RESUME=1 to continue it)." >&2
  exit 1
fi
mkdir -p "$RUN_ROOT"

# Save the exact open-model configurations next to this run. Never save keys.
"$RM_PY" - "$CONFIG_ROOT" "$RUN_ROOT" <<'PY'
import json
import os
import sys
from pathlib import Path

import yaml

source = Path(sys.argv[1])
root = Path(sys.argv[2])
config_root = root / "configs"
config_root.mkdir(parents=True, exist_ok=True)
settings = {
    "model": os.environ["KEY_GENERATOR_MODEL"],
    "embedding_model": os.environ["EMBEDDING_MODEL"],
    "embedding_dims": int(os.environ["EMBEDDING_DIMS"]),
    "llm_base_url": os.environ["LLM_BASE_URL"],
    "embedding_base_url": os.environ["WORKLOAD_EMBEDDING_BASE_URL"],
    "baselines": os.environ["BASELINES"].split(),
    "benchmarks": os.environ["BENCHMARKS"].split(),
    "top_k": int(os.environ["TOP_K"]),
    "final_top_k": int(os.environ["FINAL_TOP_K"]),
    "longmemeval_data": os.environ["LONGMEMEVAL_DATA"],
    "beam_input": os.environ["BEAM_INPUT"],
    "membench_input": os.environ["MEMBENCH_INPUT"],
    "membench_agent_view": os.environ["MEMBENCH_AGENT_VIEW"],
    "membench_slice": os.environ["MEMBENCH_SLICE"],
    "membench_branches": os.environ["MEMBENCH_BRANCHES"],
}
manifest_path = root / "run-config.json"
if manifest_path.exists() and json.loads(manifest_path.read_text()) != settings:
    raise SystemExit("Run configuration differs from the existing run-config.json")
manifest_path.write_text(json.dumps(settings, indent=2) + "\n")
for method in ("a_mem", "mem0", "lightmem"):
    config = yaml.safe_load((source / f"{method}_vllm_bge_m3.yaml").read_text())
    config["model"] = settings["model"]
    if method == "a_mem":
        config["a_mem_embedding_model"] = settings["embedding_model"]
    elif method == "mem0":
        config["mem0_embedder_model"] = settings["embedding_model"]
        config["mem0_embedding_served_model"] = settings["embedding_model"]
        config["mem0_embedding_dims"] = settings["embedding_dims"]
    else:
        config["lightmem_embedding_model"] = settings["embedding_model"]
        config["lightmem_embedding_dims"] = settings["embedding_dims"]
    (config_root / f"{method}.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )
PY

export A_MEM_AGENT_CONFIG="$RUN_ROOT/configs/a_mem.yaml"
export MEM0_AGENT_CONFIG="$RUN_ROOT/configs/mem0.yaml"
export LIGHTMEM_AGENT_CONFIG="$RUN_ROOT/configs/lightmem.yaml"
export REUSE_BASELINE_RESULTS="$RESUME"

exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
printf '%s\n' "$$" > "$RUN_ROOT/runner.pid"
printf 'Run root: %s\nModel: %s\nBenchmarks: %s\nStages: %s\nLimit: %s\nRetrieval only: %s\nFull-Scan: %s (document workers=%s)\n' \
  "$RUN_ROOT" "$OPEN_MODEL" "$BENCHMARKS" "${stage_list[*]}" "$LIMIT" \
  "$RETRIEVAL_ONLY" "$RUN_FULL_SCAN" "$FULL_SCAN_WORKERS"
if [[ -n "$WAIT_FOR_PID" ]]; then
  printf 'Waiting for existing workload process %s to finish.\n' "$WAIT_FOR_PID"
  while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
    sleep 30
  done
fi

failed=0
for benchmark in "${benchmark_list[@]}"; do
  for stage in "${stage_list[@]}"; do
    printf '\n=== %s: %s ===\n' "$benchmark" "$stage"
    started=$SECONDS
    if [[ "$stage" == full_scan ]]; then
      case "$benchmark" in
        longmemeval) full_scan_data="$LONGMEMEVAL_DATA"; full_scan_limit="$LIMIT" ;;
        beam|membench) full_scan_data="$RUN_ROOT/$benchmark/input/dataset.json"; full_scan_limit=0 ;;
      esac
      if DATA="$full_scan_data" OUT="$RUN_ROOT/$benchmark/full-scan" \
          LIMIT="$full_scan_limit" TOP_K="$TOP_K" WORKERS="$FULL_SCAN_WORKERS" \
          LLM_PROVIDER=vllm LLM_BASE_URL="$LLM_BASE_URL" \
          LLM_API_KEY_ENV=WORKLOAD_API_KEY FULL_SCAN_MODEL="$FULL_SCAN_MODEL" \
          FULL_SCAN_REASONING_EFFORT="$FULL_SCAN_REASONING_EFFORT" \
          FULL_SCAN_MAX_COMPLETION_TOKENS="$FULL_SCAN_MAX_COMPLETION_TOKENS" \
          REUSE_RESULT="$FULL_SCAN_REUSE_RESULT" \
          bash "$RM_ROOT/bash/Full-scan.sh"; then
        status=0
      else
        status=$?
      fi
    else
      case "$benchmark" in
        longmemeval)
          if BASELINES="$stage" DATA="$LONGMEMEVAL_DATA" OUT="$RUN_ROOT/longmemeval" \
              bash "$RM_ROOT/bash/run_longmemeval.sh"; then status=0; else status=$?; fi
          ;;
        beam)
          if BASELINES="$stage" BENCHMARK=beam BEAM_SCALE=100K OUT="$RUN_ROOT/beam" \
              NORMALIZED_DATA="$RUN_ROOT/beam/input/dataset.json" \
              bash "$RM_ROOT/bash/run_benchmark.sh"; then status=0; else status=$?; fi
          ;;
        membench)
          if BASELINES="$stage" BENCHMARK=membench OUT="$RUN_ROOT/membench" \
              NORMALIZED_DATA="$RUN_ROOT/membench/input/dataset.json" \
              bash "$RM_ROOT/bash/run_benchmark.sh"; then status=0; else status=$?; fi
          ;;
      esac
    fi
    elapsed=$((SECONDS - started))
    printf '%s/%s\t%s\t%s\n' "$benchmark" "$stage" "$status" "$elapsed" >> "$RUN_ROOT/status.tsv"
    printf '%s/%s: exit=%s, elapsed=%ss\n' "$benchmark" "$stage" "$status" "$elapsed"
    if ((status != 0)); then failed=1; fi
  done
done

printf '\nRun root: %s\nStatus file: %s/status.tsv\n' "$RUN_ROOT" "$RUN_ROOT"
exit "$failed"
