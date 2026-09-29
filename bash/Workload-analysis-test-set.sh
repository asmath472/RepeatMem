#!/usr/bin/env bash
# Run a small, fixed workload (3 corpus-query pairs per benchmark) to profile
# construction time and Mem0 search-only latency for native memory systems.
#
# Example:
#   export VLLM_API_KEY=token
#   LLM_API_KEY_ENV=VLLM_API_KEY LLM_BASE_URL=http://localhost:8000/v1 \
#   OPEN_MODEL=Qwen/Qwen3-8B bash bash/Workload-analysis-test-set.sh
#
# Native configs default to MemoryData's existing open-model configurations.
# Point A_MEM_AGENT_CONFIG, MEM0_AGENT_CONFIG, and LIGHTMEM_AGENT_CONFIG at
# configs for your own vLLM/embedding endpoints when they differ.

set -euo pipefail
trap 'printf "\nWorkload run failed. Check line %s.\n" "$LINENO" >&2' ERR

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MD_ROOT="${MD_ROOT:-/mnt/disk1/shan/AgentMemory/MemoryData}"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
TEST_ROOT="${TEST_ROOT:-$RM_ROOT/artifacts/workload-analysis-test-set}"
RUN_ROOT="${RUN_ROOT:-$TEST_ROOT/runs}"
OPEN_MODEL="${OPEN_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-http://localhost:8001/v1}"
LLM_API_KEY_ENV="${LLM_API_KEY_ENV:-VLLM_API_KEY}"
WORKERS="${WORKERS:-1}"
TOP_K="${TOP_K:-10}"
BASELINES="${BASELINES:-a_mem mem0 lightmem}"
RETRIEVAL_ONLY="${RETRIEVAL_ONLY:-1}"
A_MEM_AGENT_CONFIG="${A_MEM_AGENT_CONFIG:-$TEST_ROOT/configs/a_mem_vllm_bge_m3.yaml}"
MEM0_AGENT_CONFIG="${MEM0_AGENT_CONFIG:-$TEST_ROOT/configs/mem0_vllm_bge_m3.yaml}"
LIGHTMEM_AGENT_CONFIG="${LIGHTMEM_AGENT_CONFIG:-$TEST_ROOT/configs/lightmem_vllm_bge_m3.yaml}"

[[ -x "$RM_PY" ]] || { echo "Python executable is unavailable: $RM_PY" >&2; exit 1; }
[[ -f "$MD_ROOT/main.py" ]] || { echo "MemoryData is unavailable: $MD_ROOT" >&2; exit 1; }
[[ -n "${!LLM_API_KEY_ENV:-}" ]] || { echo "Set $LLM_API_KEY_ENV." >&2; exit 1; }
for config in "$A_MEM_AGENT_CONFIG" "$MEM0_AGENT_CONFIG" "$LIGHTMEM_AGENT_CONFIG"; do
  [[ -f "$config" ]] || { echo "Native open-model config is unavailable: $config" >&2; exit 1; }
done

# The default MemoryData open-model configs use OPENAI_API_KEY. Reuse the vLLM
# token unless the caller explicitly supplied a distinct native key.
export WORKLOAD_API_KEY="${WORKLOAD_API_KEY:-${!LLM_API_KEY_ENV}}"
export WORKLOAD_LLM_BASE_URL="$LLM_BASE_URL"
export WORKLOAD_EMBEDDING_BASE_URL="$EMBEDDING_BASE_URL"
# Keep external MemoryData helpers that only inspect OpenAI-standard names
# compatible with this local OpenAI-compatible workload endpoint.
export OPENAI_API_KEY="${OPENAI_API_KEY:-$WORKLOAD_API_KEY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-$LLM_BASE_URL}"
mkdir -p "$RUN_ROOT"

# A selected baseline starts from clean native, retrieval, and answer artifacts.
if [[ " $BASELINES " == *" mem0 "* ]]; then
  printf 'Removing Mem0 artifacts under %s\n' "$RUN_ROOT"
  rm -f -- \
    "$RUN_ROOT/mem0-search-latency-summary.json" \
    "$RUN_ROOT/mem0-search-latency-summary.md"
  for benchmark in longmemeval beam membench; do
    benchmark_out="$RUN_ROOT/$benchmark"
    for relative_path in \
      baseline/mem0 \
      comparison/mem0 \
      answers/mem0 \
      evaluation/mem0; do
      rm -rf -- "$benchmark_out/$relative_path"
    done
  done
fi

for benchmark in longmemeval beam membench; do
  data="$TEST_ROOT/$benchmark/dataset.json"
  out="$RUN_ROOT/$benchmark"
  [[ -f "$data" ]] || { echo "Missing test dataset: $data" >&2; exit 1; }
  printf '\n=== %s: 3 corpus-query workload pairs ===\n' "$benchmark"
  LIMIT=0 \
  DATA="$data" \
  OUT="$out" \
  BASELINES="$BASELINES" \
  TOP_K="$TOP_K" \
  WORKERS="$WORKERS" \
  RETRIEVAL_ONLY="$RETRIEVAL_ONLY" \
  REUSE_BASELINE_RESULTS=0 \
  BASELINE_INDEX_MANIFEST='' \
  LLM_PROVIDER=vllm \
  LLM_BASE_URL="$LLM_BASE_URL" \
  LLM_API_KEY_ENV="$LLM_API_KEY_ENV" \
  KEY_GENERATOR_MODEL="$OPEN_MODEL" \
  SELECTOR_MODEL="$OPEN_MODEL" \
  A_MEM_AGENT_CONFIG="$A_MEM_AGENT_CONFIG" \
  MEM0_AGENT_CONFIG="$MEM0_AGENT_CONFIG" \
  LIGHTMEM_AGENT_CONFIG="$LIGHTMEM_AGENT_CONFIG" \
  bash "$RM_ROOT/bash/run_longmemeval.sh"
done

"$RM_PY" - "$RUN_ROOT" <<'PY2'
import json
import sys
from pathlib import Path

run_root = Path(sys.argv[1])
rows = []
search_latency_rows = []
for benchmark_dir in sorted(path for path in run_root.iterdir() if path.is_dir()):
    manifest_path = benchmark_dir / "index-build" / "construction_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        rows.append({
            "benchmark": benchmark_dir.name,
            "method": "RepeatMem",
            "construction_seconds": manifest.get("construction_duration_seconds"),
            "parallel_wall_seconds": manifest.get("construction_duration_seconds"),
            "source": str(manifest_path),
        })
    for method, label in (("a_mem", "A-Mem"), ("mem0", "Mem0"), ("lightmem", "LightMem")):
        report_path = benchmark_dir / "baseline" / method / "native_inference_report.json"
        checkpoints = sorted((benchmark_dir / "baseline" / method / "native" / "inference_checkpoints").glob("*.json"))
        if not report_path.is_file():
            continue
        construction_seconds = 0.0
        for checkpoint_path in checkpoints:
            records = json.loads(checkpoint_path.read_text()).get("records") or []
            if records:
                construction_seconds += float(records[0].get("memory_construction_time") or 0.0)
        report = json.loads(report_path.read_text())
        rows.append({
            "benchmark": benchmark_dir.name,
            "method": label,
            "construction_seconds": construction_seconds,
            "parallel_wall_seconds": report.get("duration_seconds"),
            "source": str(report_path),
        })
        search_stats = report.get("retrieval_search_latency")
        if method == "mem0" and search_stats:
            search_latency_rows.append({
                "benchmark": benchmark_dir.name,
                "method": label,
                **search_stats,
                "source": str(report_path),
            })
payload = {"schema_version": "repeatmem.workload-construction-summary.v1", "rows": rows}
(run_root / "construction-summary.json").write_text(json.dumps(payload, indent=2) + "\n")
lines = ["# Workload construction-time summary", "", "| Benchmark | Method | Construction time (sum) | Run wall-clock |", "|---|---|---:|---:|"]
for row in rows:
    def fmt(value):
        return "N/A" if value is None else f"{float(value):.2f}s"
    lines.append(f"| {row['benchmark']} | {row['method']} | {fmt(row['construction_seconds'])} | {fmt(row['parallel_wall_seconds'])} |")
(run_root / "construction-summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
latency_payload = {
    "schema_version": "repeatmem.mem0-search-latency.v1",
    "measurement": "Mem0 Memory.search() wall time; excludes answer generation",
    "rows": search_latency_rows,
}
(run_root / "mem0-search-latency-summary.json").write_text(
    json.dumps(latency_payload, indent=2) + "\n"
)
search_lines = [
    "# Mem0 search-only latency",
    "",
    "Measured around Mem0 Memory.search(); answer generation is excluded.",
    "",
    "| Benchmark | Method | Queries | Mean | Median | P95 | Total |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for row in search_latency_rows:
    def fmt(value):
        return "N/A" if value is None else f"{float(value):.3f}s"
    search_lines.append(
        f"| {row['benchmark']} | {row['method']} | {row['query_count']} | "
        f"{fmt(row['mean_seconds'])} | "
        f"{fmt(row['median_seconds'])} | {fmt(row['p95_seconds'])} | "
        f"{fmt(row['total_seconds'])} |"
    )
(run_root / "mem0-search-latency-summary.md").write_text(
    "\n".join(search_lines) + "\n"
)
print("\n".join(search_lines))
PY2
