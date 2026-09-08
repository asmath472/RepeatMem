# RepeatMem

이 저장소는 LongMemEval 원문으로 RepeatMem의 entity → document 역색인을 자동 구축하고, A-Mem·Mem0·LightMem의 native retrieval을 같은 원문 문서 예산에서 각각 비교한다.

구현은 BEAM의 단어 점수 기반 `RepeatIndex`가 아니다. `MemoryData/benchmark/longmemeval/build_repetative_memory_blind.py`와 실행 스크립트의 실제 흐름을 기준으로 다음 단계를 독립 실행·저장한다.

1. 각 세션을 다른 세션 및 기존 엔티티 ID와 독립적으로 OpenIE 추출한다.
2. 이름·별칭 일치와 임베딩 cosine 근접 이웃으로 서로 다른 세션의 후보 쌍을 만든다.
3. LLM이 모든 후보 쌍의 동일 엔티티 여부를 검증한다.
4. 승인된 쌍의 connected component를 만든다.
5. LLM이 각 클러스터를 최종 검증하고, 최소 두 원문 세션에 등장한 안정적인 엔티티만 역색인 행으로 만든다.
6. 질문 시 LLM이 query와 entity key의 JOIN에 해당하는 엔티티 선택을 수행한다.
7. 선택된 posting의 원문 세션을 먼저 넣고, 남은 자리만 해당 memory system의 원래 top-k 검색 결과로 채운다.

## 파일

- `src/repeatmem.py`: 안전 코퍼스 생성, 엔티티 구축 5단계, 캐시, 역색인, query→entity 선택, 검색 결과 결합 및 검증
- `src/run_longmemeval.py`: LongMemEval 준비부터 구축, 세 baseline 실행/가져오기, 보강, 답변, 평가까지의 단계별 CLI
- `src/test_repeatmem.py`: 고정응답 재현, 원문 ID 매핑, 결합 정책, 저장·복원 및 세 baseline 경로 테스트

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

LongMemEval의 `session_segments`가 있으면 각 `neutral_source_id`를 `container_session_id` 원문 세션으로 접는다. 중복 source ID, 불완전 세그먼트, 내용·순서·날짜·파일 해시 불일치는 오류다.

### 2. RepeatMem 역색인 구축

```bash
"$RM_PY" src/run_longmemeval.py build-index \
  --safe-corpus "$OUT/prepared/safe-corpus.json" \
  --artifact-root "$OUT/index-build" \
  --output-index "$OUT/repeatmem-index.json" \
  --extractor-model gpt-5-nano-2025-08-07 \
  --verifier-model gpt-5-mini \
  --embedding-model text-embedding-3-small \
  --workers 4
```

기본값은 원본 구현과 같은 이름·별칭 후보에 embedding 최근접 후보 4개와 cosine threshold 0.62를 더한다. 승인 confidence threshold는 0.75다. 모델, batch, threshold, token 제한은 `build-index --help`에서 모두 변경할 수 있다.

`--force`가 없으면 요청 입력과 설정 hash가 같은 extraction, embedding, pair verification, finalization 산출물을 재사용한다. 응답 일부 누락이나 잘못된 ID는 빈 결과로 대체하지 않고 실패시킨다.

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

- `extraction_batches/`: 세션별 독립 OpenIE 요청·응답
- `entity_cards.json`: deduplicate된 session-local card
- `entity_embeddings.json`: embedding과 호출 trace
- `candidate_pairs.json`: 이름·별칭/embedding 후보 쌍
- `verification_batches/`, `identity_decisions.json`: 쌍별 동일성 판정
- `verified_clusters.json`: 승인 edge와 connected component
- `finalization_batches/`: 클러스터 최종 LLM 검증
- `inverted_index.json`: 최소 두 세션 posting을 가진 최종 행
- `build_report.json`: 수량, 설정, cache hit 및 단계 요약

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

- 핵심 구축 알고리즘, 후보 생성, LLM 쌍 검증, component 구성, 최종 검증, 최소 2세션 규칙과 retrieval 결합 순서는 유지했다. 후보 생성은 원본 함수와 고정 입력으로 직접 동치 테스트한다.
- 구축 입력 경계를 코드 schema로 강제하고 원본 session ID도 opaque ID로 바꾼다. 원본의 느슨한 응답 파싱 대신 모든 요청 대상과 반환 ID를 완전 검증한다.
- 파일명과 JSON 필드는 `session` 대신 `document`를 일관되게 사용하지만, 현재 LongMemEval에서는 최종 예산 단위가 원문 haystack session이다.
- baseline adapter를 다시 구현하지 않는다. MemoryData의 공개 CLI와 설정 복사본을 사용하고 native provenance를 필수로 검증한다. provenance가 없는 과거 결과는 가져오지 않는다.
- A-Mem의 한 memory 결과가 여러 source ID를 가리키면 그 group을 원문 세션으로 펼친 뒤 deduplicate한다. 이 때문에 native memory 항목 수와 최종 원문 세션 수는 1:1이 아닐 수 있다.
- API 오류, 인증 실패, 잘못된 JSON, 누락된 판정은 조용히 다른 검색이나 빈 선택으로 대체하지 않는다. 실패한 단계의 기존 정상 캐시는 다음 실행에서 재사용할 수 있다.
- 답변 평가는 MemoryData의 현재 metric 구현에 의존한다. 완전 독립 배포를 원하면 해당 metric과 각 baseline 의존성을 별도로 고정해야 한다.

## 검증

```bash
cd /mnt/disk1/shan/RepeatMem
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m unittest discover -s src -v
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m py_compile \
  src/repeatmem.py src/run_longmemeval.py src/test_repeatmem.py
```

테스트는 session-local 추출→후보→동일성→cluster→최종 index의 고정응답 재현, 원본 candidate 함수와의 동치, cache 저장·복원, query JOIN, 세 baseline provenance 형식, 세그먼트→원문 매핑, RepeatMem 우선/중복 제거/예산/시간순 정렬, 빈 선택 fallback, 알 수 없는 ID 거부, 답변 prompt의 원문 제한을 확인한다. 고정응답 테스트 통과를 live API 품질 검증으로 간주하지 않는다.

## Bash 스크립트 실행

```bash
cd /mnt/disk1/shan/RepeatMem
# OPENAI_API_KEY를 환경변수로 설정한 뒤 실행
./bash/run_longmemeval.sh
# 전체 데이터 + 세 baseline
LIMIT=0 BASELINES="a_mem mem0 lightmem" ./bash/run_longmemeval.sh
```
