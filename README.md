# RepeatMem

This repository builds a RepeatMem phrase-to-document inverted index over
LongMemEval sessions and compares A-Mem, Mem0, and LightMem under the same raw
document budget.

1. Process every session chunk independently with HippoRAG's one-shot NER.
2. Condition a second one-shot OpenIE call on the extracted named entities.
3. Retain valid `(subject, predicate, object)` triples.
4. Normalize every subject and object with case folding, punctuation removal,
   and whitespace folding.
5. Aggregate exact normalized phrases into document postings and retain phrases
   observed in at least two distinct documents.
6. At query time, select index rows with an LLM, expand their postings, and fill
   unused slots from the native memory system's original top-k results.

Construction performs no semantic entity merge, embedding match, pairwise LLM
identity verification, or connected-component clustering.

## 파일

- `src/methods/memconstruct/openie.py`: Active two-stage OpenIE and phrase index construction.
- `src/methods/memconstruct/repeatmem.py`: Former constructor retained for legacy artifact compatibility.
- `src/methods/meminference/repeatmem.py`: Index selection, posting expansion, and baseline merging.
- `src/methods/common.py`: Shared schemas, serialization, and corpus/ID mapping.
- `src/run_longmemeval.py`: Staged LongMemEval command-line harness.
- `src/build_baseline_indexes.py`: Native baseline index catalog and build-only harness.
- `bash/build_baseline_indexes.sh`: Configurable entry point for existing and missing indexes.
- `src/examples/run_live_example.py`: Small live API construction and inference example.
- `data/repeatmem_live_example/input.json`: Short example adapted from LongMemEval case `5a4f22c0`.

`MemoryData`는 읽고 실행할 뿐 수정하지 않는다. baseline은 각 구현의 adapter를 그대로 사용하는 `MemoryData/main.py`를 명시적인 subprocess로 실행한다. 공통 Vector RAG로 대체하지 않는다.

## 설치와 설정

Python 3.10 이상과 OpenAI 호환 API가 필요하다. 이 환경에서는 MemoryData용 환경에 필요한 패키지와 세 baseline 의존성이 설치되어 있다.

```bash
RM_ROOT=/mnt/disk1/shan/RepeatMem
MD_ROOT=/mnt/disk1/shan/AgentMemory/MemoryData
RM_PY=/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python
DATA=/mnt/disk1/shan/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json
OUT=/mnt/disk1/shan/RepeatMem/artifacts/longmemeval
export OPENAI_API_KEY='...'
cd "$RM_ROOT"
```

다른 환경을 쓰면 최소한 `openai`, `PyYAML`, `numpy`, `scikit-learn`과 선택한 A-Mem/Mem0/LightMem의 MemoryData 의존성을 설치해야 한다. API 키 이름은 기본적으로 `OPENAI_API_KEY`이며, 모델 단계마다 `--api-key-env`와 `--base-url`을 지정할 수 있다. 비밀값은 산출물의 명령 기록에 넣지 않는다.

먼저 소량으로 확인하려면 아래 `prepare` 명령에 `--limit 3`을 추가한다. 이후 모든 단계는 그때 생성된 동일한 `safe-corpus.json`, `mapping.json`, dataset selection을 사용해야 한다.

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
"$RM_PY" src/run_longmemeval.py prepare \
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
"$RM_PY" src/run_longmemeval.py build-index \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --artifact-root "$OUT/index-build" \
  --output-index "$OUT/repeatmem-index.json" \
  --extractor-model gpt-5-nano-2025-08-07 \
  --ner-max-completion-tokens 512 \
  --triple-max-completion-tokens 2048 \
  --minimum-distinct-documents 2 \
  --workers 4
```

Each chunk makes one NER call and one NER-conditioned triple call. Valid
responses are cached by the complete request hash. An invalid schema is tried
at most three times; after the third failure, the context is cached as skipped
with an empty stage result and construction continues. Skip details are stored
in each corpus `build_report.json`. Pass `--force` to make new OpenIE calls.

The RepeatMem-only wall time is printed after this stage and stored as
`construction_duration_seconds` in `index-build/construction_manifest.json`.
Empty model responses use the same fixed three-attempt policy with an adaptive
completion-token budget. Retry counts are not exposed as run options.

### 3. A-Mem, Mem0, LightMem baseline 실행

세 조건 모두 같은 `DATA`, 준비 파일, `--top-k`, question-date query 정책을 사용한다. 예시는 최종 원문 세션 예산 10이다.

```bash
"$RM_PY" src/run_longmemeval.py run-baseline \
  --baseline a_mem \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --agent-config "$MD_ROOT/config/gpt5_nano/a_mem.yaml" \
  --memorydata-root "$MD_ROOT" --python "$RM_PY" --top-k 10 \
  --output-root "$OUT/baseline/a_mem"

"$RM_PY" src/run_longmemeval.py run-baseline \
  --baseline mem0 \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --agent-config "$MD_ROOT/config/gpt5_nano/mem0.yaml" \
  --memorydata-root "$MD_ROOT" --python "$RM_PY" --top-k 10 \
  --output-root "$OUT/baseline/mem0"

"$RM_PY" src/run_longmemeval.py run-baseline \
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
"$RM_PY" src/run_longmemeval.py import-baseline \
  --baseline a_mem \
  --dataset "$DATA" \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --mapping "$OUT/prepared/mapping.json" \
  --memorydata-results /absolute/path/to/a_mem_results.json \
  --top-k 10 --output "$OUT/baseline/a_mem/retrieval.json"
```

`--allow-query-policy-mismatch`는 과거 산출물 진단 전용이다. 이를 사용한 결과는 동일 조건의 공정 비교로 간주하면 안 된다.

### 4. RepeatMem 보강

```bash
for BASELINE in a_mem mem0 lightmem; do
  "$RM_PY" src/run_longmemeval.py augment \
    --dataset "$DATA" \
    --safe-corpus "$OUT/prepared/safe-corpus.json" \
    --mapping "$OUT/prepared/mapping.json" \
    --index "$OUT/repeatmem-index.json" \
    --baseline-retrieval "$OUT/baseline/$BASELINE/retrieval.json" \
    --output-root "$OUT/comparison/$BASELINE" \
    --top-k 10 \
    --selector-model gpt-5-nano-2025-08-07
done
```

각 질문의 완전한 query→entity 호출 trace는 `comparison/<baseline>/selections/<question_id>.json`, 두 retrieval 조건은 `comparison/<baseline>/retrieval.json`에 저장된다. `--selection-replay /path/selections.json`은 고정응답 회귀 테스트나 명시적 재현용이며 live LLM 선택 실험을 뜻하지 않는다.

결합 정책은 기존 RepeatMem 실행 코드와 같다.

1. 선택된 entity row 순서와 posting 순서로 연결 원문 세션을 수집한다.
2. 중복을 제거하고 최대 top-k까지만 RepeatMem 세션을 우선 배정한다.
3. baseline의 원래 top-k 내부 결과만 순위 순으로 보충한다. top-k 아래 결과는 쓰지 않는다.
4. 다시 중복 제거하고 예산을 자른 뒤, 답변 모델에 넘길 때 원문 코퍼스 순서로 정렬한다.
5. 엔티티가 선택되지 않거나 posting이 비면 같은 baseline top-k가 그대로 fallback이다.

RepeatMem posting이 예산 때문에 제외된 문서, baseline이 실제로 채운 문서, 중복 수, budget 준수, 최종 정렬 결과가 모두 retrieval trace에 남는다.

### 5. 같은 모델로 답변 생성

```bash
for BASELINE in a_mem mem0 lightmem; do
  "$RM_PY" src/run_longmemeval.py answer \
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
  "$RM_PY" src/run_longmemeval.py evaluate \
    --dataset "$DATA" \
    --answers "$OUT/answers/$BASELINE/answers.json" \
    --memorydata-root "$MD_ROOT" \
    --output "$OUT/evaluation/$BASELINE.json"
done
```

평가는 이 단계에서만 정답과 `answer_session_ids`를 읽는다. 답변 점수는 MemoryData의 `utils.eval_other_utils.calculate_metrics`를 사용하며, 원문 세션 oracle recall/precision/full coverage도 함께 기록한다. 출력에는 baseline과 baseline+RepeatMem의 집계, 질문별 paired 결과, F1 win/tie/loss가 있다.

## 구축 산출물

`index-build/<question_id>/`에 다음을 저장한다.

- `openie/ner/`: Per-chunk NER requests, responses, and traces.
- `openie/triples/`: Per-chunk NER-conditioned triple requests, responses, and traces.
- `openie_results.json`: Parsed NER entities and valid triples per chunk.
- `phrase_occurrences.json`: Every normalized phrase and its retention decision.
- `inverted_index.json`: Phrase rows retained by the distinct-document rule.
- `build_report.json`: Counts and NER/triple cache hits.

루트의 `construction_manifest.json`과 `repeatmem-index.json`은 안전 코퍼스 hash와 모델 설정을 보존한다. 원문과 모델 입출력이 산출물에 포함되므로 저장 위치의 접근 권한을 별도로 관리해야 한다.

## 기존 자동 구축 산출물 가져오기

MemoryData가 만든 기존 `repetative_memory_*.json`을 변환할 수 있다. 같은 question ID만으로는 충분하지 않으므로, 그 구축에 실제 사용된 opaque corpus를 반드시 함께 검증한다.

```bash
"$RM_PY" src/run_longmemeval.py import-legacy-index \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --legacy-index "$MD_ROOT/benchmark/longmemeval/repetative_memory_medium10c_auto_blind.json" \
  --legacy-opaque-corpus "$MD_ROOT/benchmark/longmemeval/repetative_memory_medium10c_sessions_opaque.json" \
  --output-index "$OUT/repeatmem-index.json"
```

opaque ID별 날짜 또는 user text가 다르면 변환을 거부한다. 이름이 같은 파생 dataset이더라도 세션 내용이 다르면 baseline이나 index를 섞을 수 없다.

## 원본 구현과의 차이 및 제한

- The active constructor adopts HippoRAG's two-stage NER-conditioned OpenIE prompt structure.
- The phrase index after OpenIE is a RepeatMem rule: exact normalized subject/object aggregation with a two-document minimum.
- The index represents repeated entity phrases; it does not claim full entity resolution across aliases or ambiguous names.
- Construction input schemas exclude questions, answers, oracle IDs, assistant turns, and original session IDs.
- The final retrieval budget unit in LongMemEval is one original haystack session.
- baseline adapter를 다시 구현하지 않는다. MemoryData의 공개 CLI와 설정 복사본을 사용하고 native provenance를 필수로 검증한다. provenance가 없는 과거 결과는 가져오지 않는다.
- A-Mem의 한 memory 결과가 여러 source ID를 가리키면 그 group을 원문 세션으로 펼친 뒤 deduplicate한다. 이 때문에 native memory 항목 수와 최종 원문 세션 수는 1:1이 아닐 수 있다.
- API 오류, 인증 실패, 잘못된 JSON, 누락된 판정은 조용히 다른 검색이나 빈 선택으로 대체하지 않는다. 실패한 단계의 기존 정상 캐시는 다음 실행에서 재사용할 수 있다.
- 답변 평가는 MemoryData의 현재 metric 구현에 의존한다. 완전 독립 배포를 원하면 해당 metric과 각 baseline 의존성을 별도로 고정해야 한다.

## 검증

```bash
cd /mnt/disk1/shan/RepeatMem
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m unittest discover -s src -v
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m py_compile \
  src/run_longmemeval.py src/examples/run_live_example.py \
  src/methods/common.py src/methods/memconstruct/openie.py \
  src/methods/meminference/repeatmem.py
```

Unit tests cover two-stage OpenIE, exact phrase normalization and aggregation,
cache reuse, query selection, all baseline provenance formats, ID mapping,
budgeted merge order, fallback behavior, and raw-session-only answer prompts.
The separate live example below uses actual model responses rather than fixtures.

## Live API example

The default example is adapted from LongMemEval knowledge-update case
`5a4f22c0`. It contains two relevant user utterances and one distractor user
utterance from that case. Original session IDs, assistant utterances, oracle
labels, and the reference answer are excluded. The demonstration baseline is a
manual ranking that misses the updated company document.

The run bypasses OpenIE caches by default, so NER, triple extraction, and query
selection all use live model responses. It does not use scripted model outputs.

```bash
cd /mnt/disk1/shan/RepeatMem
export OPENAI_API_KEY='...'
./bash/run_live_example.sh
```

The input is `data/repeatmem_live_example/input.json`. Inspect the full model
outputs, index rows, selected rows, and merged documents under
`artifacts/longmemeval_openie_example/`. Set `USE_CACHE=1` to reuse validated
OpenIE responses after the first live run.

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

Rerunning the same command reuses validated OpenIE, native query, selection, and
answer artifacts. Complete any `incomplete` native indexes and regenerate the
manifest before starting a full run.
