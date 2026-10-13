
# # LightMem

# # longmemeval
# BENCHMARK=longmemeval LIMIT=0 BASELINES="lightmem" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=8 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/longmemeval" bash bash/run_benchmark.sh

# # BEAM
# BENCHMARK=beam BEAM_SCALE=100K LIMIT=0 BASELINES="lightmem" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=8 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/beam" bash bash/run_benchmark.sh

# # MemBench
# BENCHMARK=membench MEMBENCH_AGENT_VIEW=FirstAgent MEMBENCH_SLICE=aggregative MEMBENCH_BRANCHES='' LIMIT=0 BASELINES="lightmem" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=64 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/membench" bash bash/run_benchmark.sh


# # A-Mem

# #longmemeval
# BENCHMARK=longmemeval LIMIT=0 BASELINES="a_mem" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=16 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/longmemeval" bash bash/run_benchmark.sh

# # BEAM
# BENCHMARK=beam BEAM_SCALE=100K LIMIT=0 BASELINES="a_mem" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=8 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/beam" bash bash/run_benchmark.sh

# # MemBench
# BENCHMARK=membench MEMBENCH_AGENT_VIEW=FirstAgent MEMBENCH_SLICE=aggregative MEMBENCH_BRANCHES='' LIMIT=0 BASELINES="a_mem" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=16 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/membench"  bash bash/run_benchmark.sh

# # Mem0

# #longmemeval
# BENCHMARK=longmemeval LIMIT=0 BASELINES="mem0" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=16 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/longmemeval" bash bash/run_benchmark.sh

# # BEAM
# BENCHMARK=beam BEAM_SCALE=100K LIMIT=0 BASELINES="mem0" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=8 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/beam" bash bash/run_benchmark.sh

# # MemBench
# BENCHMARK=membench MEMBENCH_AGENT_VIEW=FirstAgent MEMBENCH_SLICE=aggregative MEMBENCH_BRANCHES='' LIMIT=0 BASELINES="mem0" BASELINE_INDEX_MANIFEST='' RETRIEVAL_ONLY=1 WORKERS=16 REUSE_BASELINE_RESULTS=1 OUT="$PWD/artifacts/membench" bash bash/run_benchmark.sh



# # Full-Scan
# export ARTIFACT_ROOT="$PWD/data/artifacts(20261001, main-data, nano-and-mini)"
# export OUT_ROOT="$ARTIFACT_ROOT/full-scan-user-only"

# #   LongMemEval

# BENCHMARKS=longmemeval LIMIT=0 WORKERS=8 LLM_PROVIDER=openai LLM_BASE_URL='' FULL_SCAN_MODEL=gpt-5-mini FULL_SCAN_REASONING_EFFORT=minimal REUSE_RESULT=1 bash bash/Full-scan.sh

# BEAM — 기존 beam/100K-all/input/dataset.json 사용

BENCHMARKS=beam LIMIT=0 WORKERS=32 LLM_PROVIDER=openai LLM_BASE_URL='' FULL_SCAN_MODEL=gpt-5-mini FULL_SCAN_REASONING_EFFORT=minimal REUSE_RESULT=1 bash bash/Full-scan.sh

# MemBench — 기존 membench/smoke-aggregative/input/dataset.json 사용

BENCHMARKS=membench LIMIT=0 WORKERS=32 LLM_PROVIDER=openai LLM_BASE_URL='' FULL_SCAN_MODEL=gpt-5-mini FULL_SCAN_REASONING_EFFORT=minimal REUSE_RESULT=1 bash bash/Full-scan.sh