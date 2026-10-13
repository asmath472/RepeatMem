# RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory

This is the official repository of RepeatMem (review version).

## Installation

We use uv to set up the Python environment.
Set up the uv environment with the following commands:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Next, we set up the datasets using MemoryData and external benchmarks. Place the released benchmark data in `AgentMemoryBench` (or given data zipfile name. We call this as `AgentMemoryBench` hereafter). Only the LongMemEval data is provided in the review version.
Clone MemoryData as follows:

```bash
git clone https://github.com/OpenDataBox/MemoryData.git
cd MemoryData
git checkout bdbe698
```

**Patches for MemoryData**
We patched `MemoryData` to suit our experimental setup. Apply the patches to `MemoryData` using the following steps:
1. Replace `RepeatMem/MemoryData/config` with the contents of the `AgentMemoryBench/MemoryData-patches/config` directory in the released benchmark data (delete the original directory and overwrite it).
2. Move `AgentMemoryBench/MemoryData-patches/longmemeval` to `RepeatMem/MemoryData/benchmark/longmemeval`.
3. Replace `MemoryData/benchmark/memoryagentbench/loader.py` with `AgentMemoryBench/MemoryData-patches/loader.py`
4. Replace `MemoryData/methods/a_mem/source/a_mem/memory_layer.py` with `AgentMemoryBench/MemoryData-patches/memory_layer.py`

The project directory should be structured as follows:

```txt
RepeatMem/
├── MemoryData/
│   ├── config/          # provided
│   └── ...
├── AgentMemoryBench/
├── bash/
├── src/
└── ...
```

Unless otherwise specified, all model calls in our experiments are made through the OpenAI API.
Set your OpenAI API key as follows:

```bash
export OPENAI_API_KEY=...
```

## Experiments

### Exp 1. Overall Retrieval

Run the following command to perform retrieval for all baselines:

```bash
bash bash/Overall_retrieval.sh
```

Run the following command to evaluate the retrieval results:

```bash
bash bash/Exp1_retrieval_evaluate.sh
```

### Exp 2. Open-Model Retrieval

This section describes how to perform retrieval with open models.

First, run the following commands in two separate background sessions. This requires a separate vLLM setup.

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000 --tensor-parallel-size 2
vllm serve BAAI/bge-m3 --port 8001  # in another session
```

In our experiments, we used 2 GPUs to serve the LLM. To use a single GPU, omit the `--tensor-parallel-size` argument.

Run the following command to perform retrieval with the open models:

```bash
bash bash/run_all_baselines_open_model.sh
```

### Exp 3. Downstream QA

Run the following commands to answer downstream QA questions over the retrieved sessions using the OpenAI Batch API:

```bash
bash Exp2_downstreamQA_batch_pose.sh
bash Exp2_downstreamQA_batch_download.sh  # download after the batch job completes
```

The generated answers can then be judged with LLM-as-a-judge, also via the Batch API:

```bash
bash Exp2_downstreamQA_judge_pose.sh
bash Exp2_downstreamQA_judge_download.sh  # download after the batch job completes
```

### Exp 4. RepeatMem versus Lexical Search

Run the following command to perform BM25 retrieval:

```bash
bash bash/Exp4.2_bm25.sh
```