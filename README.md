# RepeatMem

This repository builds a RepeatMem phrase-to-document inverted index over
LongMemEval-S, MemBench, and BEAM conversations and compares A-Mem, Mem0, and
LightMem under the same raw-document budget. All three benchmarks share the
same prepare → index → baseline → augment → answer → evaluate pipeline.

1. Process every session chunk independently with conversational NER key generation.
2. Keep only key phrases anchored in the target user passage.
3. Normalize every key with case folding, punctuation removal, and whitespace folding.
4. Aggregate exact normalized keys into document postings, including keys
   observed in only one document.
5. At query time, compile a safe Boolean selection program, rank soft-union
   candidates by logical distance and IDF, and fuse them with native retrieval by RRF.

Construction performs no semantic entity merge, embedding match, pairwise LLM
identity verification, or connected-component clustering.

## 파일

- `src/methods/memconstruct/openie.py`: Active NER-only key index construction.
- `src/methods/memconstruct/repeatmem.py`: Former constructor retained for legacy artifact compatibility.
- `src/methods/meminference/repeatmem.py`: Index selection, posting expansion, and baseline merging.
- `src/methods/common.py`: Shared schemas, serialization, and corpus/ID mapping.
- `src/experiments/run_longmemeval.py`: Shared staged benchmark command-line harness.
- `src/experiments/benchmark_data.py`: MemBench/BEAM normalization and multi-QA runtime adapter.
- `src/experiments/prepare_benchmark.py`: Benchmark normalization CLI.
- `bash/run_benchmark.sh`: One-command LongMemEval-S/MemBench/BEAM entry point.
- `src/experiments/build_baseline_indexes.py`: Native baseline index catalog and build-only harness.
- `src/experiments/mem0_compat.py`: Runtime compatibility handling for Mem0 structured responses.
- `bash/build_baseline_indexes.sh`: Configurable entry point for existing and missing indexes.
- `src/experiments/exp1_retrieval/evaluate.py`: Standalone retrieval-only evaluator.
- `src/experiments/exp1_retrieval/fuse.py`: Raw native/RepeatMem ranking RRF fusion.
- `src/experiments/exp1_retrieval/report.py`: Markdown table renderer for retrieval metrics.
- `bash/Exp1_retrieval_evalaute.sh`: Batch retrieval evaluation for saved artifacts.
- `bash/Exp1_retrieval_fusion.sh`: Batch RRF fusion for saved raw artifacts.
- `src/experiments/exp2_downstreamQA/openAI_batch_request_pose.py`: GPT-5-mini Batch JSONL and manifest generator.
- `bash/Exp2_downstreamQA_batch_pose.sh`: Generate native and RRF-fused downstream-QA request files.
- `src/experiments/exp2_downstreamQA/openAI_batch_request_download.py`: Download Batch output and join it to a manifest.
- `bash/Exp2_downstreamQA_batch_download.sh`: Download all locally recorded submitted Batches.
- `src/experiments/exp2_downstreamQA/openAI_batch_judge_pose.py`: Pairwise native-vs-RRF LLM-as-a-Judge Batch generator.
- `src/experiments/exp2_downstreamQA/openAI_batch_judge_download.py`: Download and parse judge verdict Batches.
- `bash/Exp2_downstreamQA_judge_pose.sh`: Create or submit all pairwise judge Batches.
- `bash/Exp2_downstreamQA_judge_download.sh`: Download all locally recorded judge Batches.
- `src/experiments/exp2_downstreamQA/evaluate_reference_f1.py`: Reference-answer F1 evaluator for downloaded answers.
- `bash/Exp2_downstreamQA_f1_report.sh`: Render native-vs-RRF reference F1 table.
- `src/examples/run_live_example.py`: Small live API construction and inference example.
- `data/repeatmem_live_example/input.json`: Short example adapted from LongMemEval case `5a4f22c0`.

`MemoryData`는 읽고 실행할 뿐 수정하지 않는다. baseline은 각 구현의 native
adapter와 저장 형식을 그대로 호출하며 공통 Vector RAG로 대체하지 않는다.

## 설치와 설정

Python 3.10 이상과 OpenAI 호환 API가 필요하다. 이 환경에서는 MemoryData용 환경에 필요한 패키지와 세 baseline 의존성이 설치되어 있다.

공통 RepeatMem 및 OpenAI Batch 도구 의존성은 repository root에서 다음으로 설치할 수 있다.

```bash
python3 -m pip install -r requirements.txt
```

```bash
RM_ROOT=/mnt/disk1/shan/RepeatMem
MD_ROOT=/mnt/disk1/shan/AgentMemory/MemoryData
RM_PY=/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python
DATA=/mnt/disk1/shan/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json
OUT=/mnt/disk1/shan/RepeatMem/artifacts/longmemeval
export OPENAI_API_KEY='...'
cd "$RM_ROOT"
```

MemBench와 BEAM은 로컬 JSON을 직접 읽으므로 benchmark 저장소 자체를 package로 설치할 필요는 없다. 기본 경로가 다르면 `BENCHMARK_ROOT`, `MEMBENCH_INPUT`, `BEAM_INPUT` 중 하나를 지정한다.

다른 환경을 쓰면 최소한 `openai`, `PyYAML`, `numpy`, `scikit-learn`과 선택한 A-Mem/Mem0/LightMem의 MemoryData 의존성을 설치해야 한다. API 키 이름은 기본적으로 `OPENAI_API_KEY`이며, 모델 단계마다 `--api-key-env`와 `--base-url`을 지정할 수 있다. 비밀값은 산출물의 명령 기록에 넣지 않는다.

먼저 소량으로 확인하려면 아래 `prepare` 명령에 `--limit 3`을 추가한다. 이후 모든 단계는 그때 생성된 동일한 `safe-corpus.json`, `mapping.json`, dataset selection을 사용해야 한다.

## Benchmark 선택과 통합 실행

원본 benchmark 저장소의 기본 위치는
`/mnt/disk1/shan/AgentMemoryBench`이다. 아래 명령은 원본을 수정하지 않고
`OUT/input/dataset.json`으로 정규화한 뒤 LongMemEval과 동일한 6단계를
실행한다.

```bash
cd /mnt/disk1/shan/RepeatMem
export OPENAI_API_KEY='...'

# MemBench: LIMIT 단위는 trajectory(= corpus, 기본 0은 전체)
BENCHMARK=membench MEMBENCH_AGENT_VIEW=FirstAgent MEMBENCH_SLICE=simple \
  MEMBENCH_BRANCHES=roles LIMIT=3 BASELINES='a_mem mem0 lightmem' \
  bash bash/run_benchmark.sh

# BEAM: LIMIT 단위는 conversation; 각 conversation의 probing QA는 모두 평가
BENCHMARK=beam BEAM_SCALE=100K LIMIT=1 BASELINES='a_mem mem0 lightmem' \
  bash bash/run_benchmark.sh

# BEAM retrieval only: answer 생성과 judge 평가는 실행하지 않음
BENCHMARK=beam BEAM_SCALE=100K LIMIT=0 BASELINES=lightmem TOP_K=20 \
  RETRIEVAL_ONLY=1 OUT=artifacts/beam/100K-all-k20 \
  bash bash/run_benchmark.sh

# 기존 LongMemEval-S도 같은 entry point로 실행 가능
BENCHMARK=longmemeval LIMIT=3 BASELINES='a_mem mem0 lightmem' \
  bash bash/run_benchmark.sh

```

MemBench 옵션은 `MEMBENCH_AGENT_VIEW=FirstAgent|ThirdAgent`,
`MEMBENCH_SLICE`(예: `simple`, `noisy`, `knowledge_update`)와
쉼표로 구분한 `MEMBENCH_BRANCHES`이다. branch를 비우면 해당 JSON의 모든
branch를 사용한다. `MEMBENCH_INPUT`으로 파일을 직접 지정할 수도 있다.

BEAM 옵션은 로컬 데이터의 `BEAM_SCALE=100K|500K|1M|10M`,
`BEAM_CONVERSATION_IDS=1,2,...`, `BEAM_INPUT`이다. 하나의 conversation은
하나의 baseline/RepeatMem index를 공유하고 그 안의 여러 probing question은
독립된 query와 결과로 기록된다. 따라서 index를 질문 수만큼 중복 구축하지 않는다.
`RETRIEVAL_ONLY=1`을 지정하면 prepare, RepeatMem index build, native baseline
retrieval, RepeatMem augmentation까지만 실행하고 answer 및 judge 단계를 생략한다.

세 benchmark에서 A-Mem, Mem0, LightMem을 오픈 모델로 새로 실행하려면:

```bash
export VLLM_API_KEY='...'
bash bash/run_all_baselines_open_model.sh
```

기본 설정은 LongMemEval-S 전체, BEAM-100K 전체, MemBench FirstAgent
aggregative/roles 전체를 새 출력 디렉터리에서 retrieval까지만 실행한다.
`RETRIEVAL_ONLY=0`은 answer와 judge도 같은 오픈 모델로 실행한다.
`RUN_ROOT=/path/to/run RESUME=1`로 중단된 실행을 이어갈 수 있다.

## 저장된 retrieval 결과만 재평가

답변 생성이나 API 호출 없이 이미 만든 `fusion/<baseline>/retrieval.json`을
평가하려면 아래 standalone evaluator를 사용한다. 정답 oracle은 normalized dataset의
`answer_session_ids`이고, 각 cutoff의 macro Recall, nDCG, full coverage(FC)를
baseline과 baseline+RepeatMem 조건별로 기록한다.

```bash
python3 src/experiments/exp1_retrieval/evaluate.py \
  --retrieval artifacts/longmemeval/fusion/mem0/retrieval.json \
  --output artifacts/retrieval-evaluation/longmemeval/mem0.json \
  --k 1 5 10
```

`--dataset`을 생략하면 retrieval artifact에 저장된 dataset 경로를 사용하며, hash가
맞지 않으면 중단한다. 과거 artifact를 다른 dataset 파일로 진단해야 할 때만
`--allow-dataset-hash-mismatch`를 사용한다.

먼저 raw `comparison/<baseline>/retrieval.json`을 equal-weight RRF로 fusion한다.

```bash
bash bash/Exp1_retrieval_fusion.sh
```

세 benchmark와 A-Mem/Mem0/LightMem의 기존 산출물을 fusion한 뒤 평가하려면 다음을
실행한다. 이 스크립트는 fusion 단계를 먼저 실행하고,
`artifacts/{longmemeval,membench,beam}` 아래의 모든 fusion 결과를 찾아
`artifacts/retrieval-evaluation/`에 같은 benchmark/run 구조로 결과를 쓴다.

```bash
bash bash/Exp1_retrieval_evalaute.sh
```

다른 artifact 위치는 두 script 모두 `ARTIFACT_ROOT=/path/to/artifacts`로 바꿀 수 있다. 기본 cutoff는
`1, 5, 10`이며, 다른 cutoff가 필요하면 evaluator bash의 `--k 1 5 10` 줄을 바꾼다.
실행 후에는 `artifacts/retrieval-evaluation/summary.md`에 baseline과 RRF fusion의
R@10, nDCG@10, FC@10 백분율 비교 표도 저장된다.
`WORKERS` 기본값은 12이며, API rate limit이나 메모리 제약이 있으면 실행 시
`WORKERS=4`처럼 낮출 수 있다. Selector 표현식 검증 실패 시 기본적으로 한 번
자동 수정을 요청하며 `SELECTOR_VALIDATION_RETRIES=0|1|2`로 횟수를 조정한다.
`run_benchmark.sh`는 기본적으로 같은 dataset, safe corpus, mapping, top-k로 만든
`baseline/<name>/retrieval.json`을 검증한 뒤 재사용한다. 강제로 baseline을 다시
실행하려면 `REUSE_BASELINE_RESULTS=0`을 지정한다. 한 실행에서 baseline이 여러
개면 baseline-independent `OUT/selection-cache.json`을 질문마다 원자적으로
checkpoint하고 모든 baseline과 재실행에서 재사용한다. 따라서 같은 query/index/
selector 설정에 대해서는 selector LLM을 한 번만 호출한다. 데이터, index, selector
설정이 바뀌면 provenance 검증이 실패하며, `REFRESH_SELECTION_CACHE=1`로
명시적으로 다시 생성할 수 있다. 동률 정렬은 baseline별 rank로 각각 다시
계산한다. schema-valid NER key 응답 cache도 재사용한다.

LongMemEval-S는 기존 `BASELINE_INDEX_MANIFEST`를 기본 사용한다. MemBench와
BEAM은 아직 manifest가 없으므로 빈 값으로 실행되며, 각 native baseline이
`OUT/baseline/<name>/native` 아래에서 index를 구축하거나 동일 normalized dataset hash의 검증된 cache를
재사용한다. 미리 만든 manifest가 생기면 `BASELINE_INDEX_MANIFEST=/path/manifest.json`
으로 같은 실행 경로에 연결할 수 있다. 정규화만 확인하려면 다음을 실행한다.

```bash
PYTHONPATH=src "$RM_PY" -m experiments.prepare_benchmark --benchmark membench \
  --agent-view FirstAgent --slice simple --branches roles --limit 3 \
  --output /tmp/membench.json

PYTHONPATH=src "$RM_PY" -m experiments.prepare_benchmark --benchmark beam \
  --beam-scale 100K --conversation-ids 1 --limit 1 \
  --output /tmp/beam.json
```

## 전체 실행

### 0. Existing LongMemEval-S baseline indexes

MemoryData's A-Mem, Mem0, and LightMem indexes remain in their native formats.
The script validates each `exp_N` directory, maps it to the dataset's
`question_id`, and writes a portable manifest. All external defaults are
declared together at the top of the Bash file. Override `EXTERNAL_ROOT`,
`MD_ROOT`, `MD_ARTIFACT_ROOT`, or `DATA` after moving the repositories.

```bash
# Read-only: validate and catalog indexes already produced by MemoryData.
bash bash/build_baseline_indexes.sh catalog

# Show which contexts would make live API calls.
DRY_RUN=1 bash bash/build_baseline_indexes.sh build

# Build all missing A-Mem and Mem0 indexes without answer queries.
export OPENAI_API_KEY='...'
BASELINES='a_mem mem0' WORKERS=4 bash bash/build_baseline_indexes.sh build
```

Use `MAX_BUILDS=1` for at most one live context per selected baseline. `START`, `END`, and
`INDICES=0,7,19` restrict the selected contexts. A directory with partial
native state is skipped unless `REBUILD_INCOMPLETE=1` is set; that option
deletes and rebuilds only partial states. `FORCE=1` rebuilds even ready
indexes and is unnecessary for a normal resume.

`WORKERS` controls process-level parallelism across independent `exp_N`
directories and defaults to 4. Every context runs in a fresh process because
Mem0 uses process-global environment configuration and native storage clients.
An abrupt native worker exit therefore fails only that context while the other
contexts continue. Blank facts are discarded before embedding. Mem0 action
responses are also checked against the temporary IDs present in its update
prompt and retried when an UPDATE or DELETE names an unavailable ID. Lower
`WORKERS` if the API returns rate-limit errors.
`BASELINES` limits construction work; the final manifest still catalogs all
three methods by default. Set `CATALOG_BASELINES` only when a subset manifest
is intentional.

Resume a failed Mem0 build with:

```bash
BASELINES='mem0' REBUILD_INCOMPLETE=1 WORKERS=4 \
  bash bash/build_baseline_indexes.sh build
```

The output is
`artifacts/baseline_indexes/longmemeval_s/manifest.json`. Each
`entry.index_dir` is relative to its baseline's `index_root`, so moving an
index tree requires changing only the root declaration and regenerating the
manifest. The build action calls MemoryData's native
`initialize_and_memorize_agent`; it does not run evaluation questions or
answer generation.

### 1. 구축용 안전 코퍼스와 ID 매핑

```bash
PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval prepare \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --manifest "$OUT/prepared/manifest.json"
```

`safe-corpus.json`에는 opaque 문서 ID, 날짜, user utterance만 들어간다. 평가 질문, 정답, oracle ID, assistant utterance, 원래 세션 ID는 들어가지 않는다. `mapping.json`은 구축 코드에 전달하지 않는 별도 파일이며 다음 관계와 해시를 보존한다.

```text
RepeatMem S0001 ──> 원문 haystack_session_id
baseline neutral/source ID ──> 원문 haystack_session_id
```

If a question contains the same session ID and exact conversation more than once,
preparation keeps its final occurrence. Conflicting content under one ID and
duplicate IDs with ambiguous segment metadata are rejected.

LongMemEval의 `session_segments`가 있으면 각 `neutral_source_id`를 `container_session_id` 원문 세션으로 접는다. 중복 source ID, 불완전 세그먼트, 내용·순서·날짜·파일 해시 불일치는 오류다.

### 2. RepeatMem 역색인 구축

```bash
PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval build-index \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --artifact-root "$OUT/index-build" \
  --output-index "$OUT/repeatmem-index.json" \
  --key-generator-model gpt-5-mini \
  --ner-max-completion-tokens 512 \
  --minimum-distinct-documents 1 \
  --workers 4
```

Each chunk makes one NER key-generation call and no triple call. Valid responses
are cached by the complete request hash. An invalid schema is tried
at most three times; after the third failure, the context is cached as skipped
with an empty stage result and construction continues. Skip details are stored
in each corpus `build_report.json`. Pass `--force` to make new NER calls.

The RepeatMem-only wall time is printed after this stage and stored as
`construction_duration_seconds` in `index-build/construction_manifest.json`.
Empty model responses use the same fixed three-attempt policy with an adaptive
completion-token budget. Retry counts are not exposed as run options.

### 3. A-Mem, Mem0, LightMem baseline 실행

세 조건 모두 같은 `DATA`, 준비 파일, `--top-k`, question-date query 정책을 사용한다. 예시는 최종 원문 세션 예산 10이다.

```bash
PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval run-baseline \
  --baseline a_mem \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --agent-config "$MD_ROOT/config/gpt5_nano/a_mem.yaml" \
  --memorydata-root "$MD_ROOT" --python "$RM_PY" --top-k 10 \
  --output-root "$OUT/baseline/a_mem"

PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval run-baseline \
  --baseline mem0 \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --agent-config "$MD_ROOT/config/gpt5_nano/mem0.yaml" \
  --memorydata-root "$MD_ROOT" --python "$RM_PY" --top-k 10 \
  --output-root "$OUT/baseline/mem0"

PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval run-baseline \
  --baseline lightmem \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --agent-config "$MD_ROOT/config/gpt5_nano/lightmem.yaml" \
  --memorydata-root "$MD_ROOT" --python "$RM_PY" --top-k 10 \
  --output-root "$OUT/baseline/lightmem"
```

각 디렉터리의 `retrieval.json`은 native memory 텍스트, native provenance group, 원문 세션으로 변환한 group, ranked/final 문서 ID를 함께 기록한다. agent 종류, native retrieve k, 원본 dataset 파일 및 각 질문의 질문·날짜·세션 내용이 모두 일치해야 import된다.

이미 생성된 MemoryData 결과를 재사용하려면 다음처럼 엄격하게 가져온다.

```bash
PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval import-baseline \
  --baseline a_mem \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --memorydata-results /absolute/path/to/a_mem_results.json \
  --top-k 10 --output "$OUT/baseline/a_mem/retrieval.json"
```

`--allow-query-policy-mismatch`는 과거 산출물 진단 전용이다. 이를 사용한 결과는 동일 조건의 공정 비교로 간주하면 안 된다.

### 4. RepeatMem 보강

Selector는 `repeatmem.selection-expression.v2` DSL의 Boolean 프로그램을
생성한다. 문법은 `key(id)`, `and`, `or`, `not`, 괄호, `none()`으로 제한되며,
전용 AST parser가 처리하므로 Python 코드는 실행되지 않는다. 문법 또는 key ID가
잘못되면 한 번 repair를 요청하고, 그래도 실패한 질문만 native 결과로 fallback한다.

프로그램을 truth cube `(required keys, forbidden keys)` 집합으로 변환한다. 각 cube의
required posting 합집합을 후보로 사용하고, required key가 없는 cube는 forbidden
posting의 corpus complement를 사용한다. 후보는 가장 가까운 satisfying assignment까지의
Hamming distance 오름차순, matched required key의 IDF 합 내림차순으로 정렬한다.

```bash
for BASELINE in a_mem mem0 lightmem; do
  PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval augment \
    --dataset "$DATA" \
    --safe-corpus "$OUT/prepared/safe-corpus.json" \
    --mapping "$OUT/prepared/mapping.json" \
    --index "$OUT/repeatmem-index.json" \
    --baseline-retrieval "$OUT/baseline/$BASELINE/retrieval.json" \
    --output-root "$OUT/comparison/$BASELINE" \
    --top-k 10 \
    --selector-model gpt-5-mini
done
```

각 질문의 완전한 query→entity trace는 `comparison/<baseline>/selections/<question_id>.json`, 두 retrieval 조건은 `comparison/<baseline>/retrieval.json`에 저장된다. 자동 캐시는 `OUT/selection-cache.json`에 질문별로 즉시 checkpoint되므로 중단 후 재실행해도 완료된 selector 호출을 반복하지 않는다. baseline별 `comparison/<baseline>/selection-replay.json`도 재현용 snapshot으로 남는다. `--selection-replay`는 외부의 고정 replay를 명시적으로 주입할 때 사용한다.

결합은 native 전체 순위와 RepeatMem 전체 순위에 동일 가중치 RRF를 적용한다.
기본 상수는 `kappa=60`이며 한 목록에 없는 문서는 그 목록에서 0을 기여한다.
최종 예산은 `min(FINAL_TOP_K, native unique document 수)`이고 기본
`FINAL_TOP_K=10`이다. fusion을 끝낸 뒤 예산을 자르며, 답변 모델에 넘길 때만
선택된 원문 세션을 corpus 순서로 정렬한다. ranked 결과와 answer-context 순서는
각각 trace에 보존된다. `RRF_KAPPA`와 `FINAL_TOP_K`로 기본값을 바꿀 수 있다.

### 5. 같은 모델로 답변 생성

```bash
for BASELINE in a_mem mem0 lightmem; do
  PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval answer \
    --dataset "$DATA" \
    --retrieval "$OUT/comparison/$BASELINE/retrieval.json" \
    --output-root "$OUT/answers/$BASELINE" \
    --answer-model gpt-5-mini \
    --answer-reasoning-effort medium
done
```

두 조건은 같은 질문, 모델, reasoning effort, token 제한과 동일한 최대 원문 세션 예산을 쓴다. prompt에는 선택된 원문 세션만 들어간다. RepeatMem의 canonical entity, 설명, 별칭, 추출 evidence는 답변 근거로 넣지 않는다. 두 조건의 최종 문서가 같으면 같은 prompt 결과를 재사용하여 불필요한 모델 변동을 피한다.

MemoryData native baseline 실행 과정이 자체 답변을 만들 수 있으나, 그 답변은 이 비교에서 사용하지 않는다. 공통 답변 단계의 결과만 평가한다.

### 6. 평가

```bash
for BASELINE in a_mem mem0 lightmem; do
  PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval evaluate \
    --dataset "$DATA" \
    --answers "$OUT/answers/$BASELINE/answers.json" \
    --memorydata-root "$MD_ROOT" \
    --output "$OUT/evaluation/$BASELINE.json"
done
```

평가는 이 단계에서만 정답과 `answer_session_ids`를 읽는다. 모든 benchmark에
MemoryData의 일반 답변 metric과 원문 document oracle
recall/precision/full coverage를 기록한다. 여기에 MemBench는 예측에서 단일
A–D label을 추출한 `choice_accuracy`를, BEAM은 원본의 각 rubric criterion을
0/0.5/1로 판정해 평균한 `beam_rubric_score`를 추가한다. BEAM judge 모델은
`JUDGE_MODEL`(기본 `gpt-4.1-mini`)로 바꿀 수 있다. 출력의
`paired_primary_metric`은 LongMemEval의 F1, MemBench의 choice accuracy,
BEAM의 rubric score에 대한 baseline+RepeatMem minus baseline 및
win/tie/loss를 담는다.

## 구축 산출물

`index-build/<question_id>/`에 다음을 저장한다.

- `ner/`: Per-chunk NER key requests, responses, and traces.
- `ner_results.json`: Parsed and target-anchored NER keys per chunk.
- `entity_occurrences.json`: Every normalized key and its retention decision.
- `inverted_index.json`: NER key rows retained by the distinct-document rule.
- `build_report.json`: Key counts, rejected unanchored keys, and NER cache hits.

루트의 `construction_manifest.json`과 `repeatmem-index.json`은 안전 코퍼스 hash와 모델 설정을 보존한다. 원문과 모델 입출력이 산출물에 포함되므로 저장 위치의 접근 권한을 별도로 관리해야 한다.

## 기존 자동 구축 산출물 가져오기

MemoryData가 만든 기존 `repetative_memory_*.json`을 변환할 수 있다. 같은 question ID만으로는 충분하지 않으므로, 그 구축에 실제 사용된 opaque corpus를 반드시 함께 검증한다.

```bash
PYTHONPATH=src "$RM_PY" -m experiments.run_longmemeval import-legacy-index \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --legacy-index "$MD_ROOT/benchmark/longmemeval/repetative_memory_medium10c_auto_blind.json" \
  --legacy-opaque-corpus "$MD_ROOT/benchmark/longmemeval/repetative_memory_medium10c_sessions_opaque.json" \
  --output-index "$OUT/repeatmem-index.json"
```

opaque ID별 날짜 또는 user text가 다르면 변환을 거부한다. 이름이 같은 파생 dataset이더라도 세션 내용이 다르면 baseline이나 index를 섞을 수 없다.

## 원본 구현과의 차이 및 제한

- The active constructor uses one conversational NER key-generation call and makes no triple call.
- The index aggregates exact normalized target-anchored NER phrases with a one-document minimum.
- The index includes both one-off and repeated entity phrases; it does not claim full entity resolution across aliases or ambiguous names.
- Construction input schemas exclude questions, answers, oracle IDs, assistant turns, and original session IDs.
- The final retrieval budget unit in LongMemEval is one original haystack session.
- MemBench의 retrieval document는 memory step 하나이고 BEAM은 인접 user/assistant turn pair 하나다. 원본 MemBench FirstAgent의 범위 밖 `target_step_id`는 `unmapped_target_step_ids`에 남기며 oracle recall의 분모에는 넣을 수 없다.
- baseline adapter를 다시 구현하지 않는다. MemoryData의 native adapter와 초기화 함수를 사용하고 native provenance를 필수로 검증한다. provenance가 없는 과거 결과는 가져오지 않는다.
- A-Mem의 한 memory 결과가 여러 source ID를 가리키면 그 group을 원문 세션으로 펼친 뒤 deduplicate한다. 이 때문에 native memory 항목 수와 최종 원문 세션 수는 1:1이 아닐 수 있다.
- API/인증 오류는 실행을 실패시킨다. 단, query→entity selector 응답만 schema가 잘못되면 해당 질문의 RepeatMem 선택을 비우고 native baseline retrieval을 그대로 사용한 뒤 다음 질문으로 진행하며, 오류와 fallback을 selection trace에 기록한다.
- 답변 평가는 MemoryData의 현재 metric 구현에 의존한다. 완전 독립 배포를 원하면 해당 metric과 각 baseline 의존성을 별도로 고정해야 한다.

## 검증

```bash
cd /mnt/disk1/shan/RepeatMem
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m unittest discover -s src -v
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m py_compile \
  src/experiments/run_longmemeval.py src/experiments/benchmark_data.py src/experiments/prepare_benchmark.py \
  src/examples/run_live_example.py src/methods/common.py \
  src/methods/memconstruct/openie.py \
  src/methods/meminference/repeatmem.py
```

Unit tests cover NER-only key generation, exact phrase normalization and aggregation,
cache reuse, query selection, all baseline provenance formats, ID mapping,
truth-cube ranking, RRF fusion, matched budgets, fallback behavior, and raw-session-only answer prompts.
The separate live example below uses actual model responses rather than fixtures.

## Live API example

The default example is adapted from LongMemEval knowledge-update case
`5a4f22c0`. It contains two relevant user utterances and one distractor user
utterance from that case. Original session IDs, assistant utterances, oracle
labels, and the reference answer are excluded. The demonstration baseline is a
manual ranking that misses the updated company document.

The run bypasses NER caches by default, so key generation and query selection
use live model responses. It does not use scripted model outputs.

```bash
cd /mnt/disk1/shan/RepeatMem
export OPENAI_API_KEY='...'
./bash/run_live_example.sh
```

The input is `data/repeatmem_live_example/input.json`. Inspect the full model
outputs, index rows, selected rows, and merged documents under
`artifacts/longmemeval_ner_example/`. Set `USE_CACHE=1` to reuse validated NER
responses after the first live run.

## Full LongMemEval harness

The harness reads the native indexes cataloged in
`artifacts/baseline_indexes/longmemeval_s/manifest.json`. It validates every
selected context before querying, so it will not silently rebuild an unavailable
native index.

```bash
cd /mnt/disk1/shan/RepeatMem
export OPENAI_API_KEY='...'

# Three-question smoke test with all methods.
LIMIT=3 BASELINES='a_mem mem0 lightmem' \
  OUT="$PWD/artifacts/smoke3-indexed" \
  ./bash/run_longmemeval.sh

# Full 500-question paired experiment.
LIMIT=0 BASELINES='a_mem mem0 lightmem' \
  OUT="$PWD/artifacts/longmemeval" \
  ./bash/run_longmemeval.sh
```

Rerunning the same command reuses validated NER keys, native query, selection, and
answer artifacts. Complete any `incomplete` native indexes and regenerate the
manifest before starting a full run.
