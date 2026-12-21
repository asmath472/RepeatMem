# RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory

This is the official repository of RepeatMem.

![RepeatMem Overview](assets/main-figure.png)

## Quick Setup

Run the initialization script from the repository root:

```bash
bash init.sh
```

`init.sh` automatically performs all setup steps:
1. Creates and syncs the Python virtual environment using `uv sync` (`pyproject.toml` + `uv.lock`).
2. Downloads `seed-datasets.tar.gz` from the [`Dataset` GitHub Release](https://github.com/asmath472/RepeatMem/releases/tag/Dataset) (if not already present locally), verifies its SHA-256 checksum, and extracts it into `AgentMemoryBench/`, providing:
   - **LongMemEval-S** (`AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json`, MIT)
   - **BEAM 100K** (`AgentMemoryBench/BEAM/chats/100K/`, MIT)
   - **MemBench FirstAgent Aggregative** (`AgentMemoryBench/Membench/MemData/FirstAgent/aggregative.json`, MIT)
   - **MemoryData patches** (`AgentMemoryBench/MemoryData-patches/`)
3. Clones [OpenDataBox/MemoryData](https://github.com/OpenDataBox/MemoryData) at commit `bdbe698`.
4. Applies the four patches from `AgentMemoryBench/MemoryData-patches/` to `MemoryData/`:
   - `MemoryData/config/`
   - `MemoryData/benchmark/longmemeval/`
   - `MemoryData/benchmark/memoryagentbench/loader.py`
   - `MemoryData/methods/a_mem/source/a_mem/memory_layer.py`

After `init.sh` completes, activate the environment and set your OpenAI API key:

```bash
source .venv/bin/activate
export OPENAI_API_KEY="your_api_key"
```

The resulting directory layout is:

```txt
RepeatMem/
├── init.sh
├── seed-datasets.tar.gz
├── MemoryData/                  # cloned & patched by init.sh
├── AgentMemoryBench/            # extracted by init.sh
│   ├── LongMemEval/
│   ├── BEAM/
│   ├── Membench/
│   └── MemoryData-patches/
├── bash/
├── src/
└── tests/
```

---

## Experiments

### Exp 1. Overall Retrieval (Table 2)

Run retrieval across all baselines (LightMem, A-Mem, Mem0, Full-Scan):

```bash
bash bash/Overall_retrieval.sh
```

> Note: `bash/Overall_retrieval.sh` defaults to `LIMIT=1` for a quick smoke check. Set `LIMIT=0` in the script for full benchmark runs.

Fuse and evaluate the retrieval results:

```bash
bash bash/Exp1_retrieval_evaluate.sh
```

The summary table is written to `artifacts/retrieval-evaluation/summary.md`.

### Exp 2. Open-Model Computation Time & Storage (Tables 3 & 4)

Start two separate vLLM servers (LLM on port `8000`, embedding model on port `8001`):

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --tensor-parallel-size 2
VLLM_API_KEY=token bash bash/Serve-bge-m3-embedding.sh
```

> Omit `--tensor-parallel-size 2` when using a single GPU.

Run open-model retrieval:

```bash
WORKLOAD_API_KEY=token bash bash/run_all_baselines_open_model.sh
```

Measure persisted memory index storage (Table 4):

```bash
bash bash/measure_memory_storage.sh
```

### Exp 3. Downstream QA & LLM-as-a-Judge (Table 5)

Generate downstream QA answers over the top-5 retrieved sessions using the OpenAI Batch API (`gpt-5-nano` in the main paper):

```bash
MODELS=gpt-5-nano SUBMIT=1 bash bash/Exp2_downstreamQA_batch_pose.sh
MODELS=gpt-5-nano bash bash/Exp2_downstreamQA_batch_download.sh  # after batch completes
```

Run order-balanced pairwise LLM-as-a-Judge evaluation (`gpt-5-mini` in the main paper):

```bash
MODELS=gpt-5-nano JUDGE_MODEL=gpt-5-mini SUBMIT=1 bash bash/Exp2_downstreamQA_judge_pose.sh
MODELS=gpt-5-nano bash bash/Exp2_downstreamQA_judge_download.sh  # after batch completes
```

### Exp 4. Analysis & Ablations (Tables 6–10)

- **RepeatMem vs. BM25 (Tables 8 & 9)**:
  ```bash
  FUSE_REPEATMEM=1 bash bash/Exp4.2_bm25.sh
  ```
- **Alternative Fusion Algorithms (Appendix Table 10)**:
  ```bash
  ALGORITHMS="combsum rbc" bash bash/Exp4.1_different-fusion-alg.sh
  ```
- **Hamming Distance & IDF Ablation (Table 7)**:
  ```bash
  PYTHONPATH=src ./.venv/bin/python src/experiments/exp4.5_hamming/main.py
  ```
- **Index-only Gain Analysis (Table 6)**:
  ```bash
  PYTHONPATH=src ./.venv/bin/python src/experiments/exp4.6_gain_analysis/main.py
  PYTHONPATH=src ./.venv/bin/python src/experiments/exp4.6_gain_analysis/fuse.py
  ```
