# Memory methods

Implement index construction under `memconstruct/` and query-time retrieval and
merging under `meminference/`. The active constructor is `memconstruct/openie.py`.
The former card-and-cluster constructor remains in `memconstruct/repeatmem.py`
only for legacy artifact compatibility and regression coverage.

## Construction

```python
from methods.memconstruct import BuildConfig, RepeatIndexBuilder, build_index_payload
```

`RepeatIndexBuilder.build_corpus(corpus_id, documents)` applies a specified
one-call protocol to every session chunk independently:

1. Conversational NER produces target-anchored retrieval phrases in `named_entities[]`.
2. Phrases are case-folded, punctuation is replaced with spaces, and whitespace
   is collapsed.
3. Exact normalized strings are aggregated into dated document postings. A row
   is retained when it occurs in at least one distinct document by default.

There is no embedding candidate stage, semantic entity merge, connected-component
clustering, triple extraction, or LLM finalization. Raw and parsed NER outputs, normalization
audit rows, the inverted index, and cache traces are persisted. Invalid response
schemas are retried and are never saved as valid caches.

## Inference

```python
from methods.meminference import RepeatIndex, compose_retrieval
```

`RepeatIndex.load(path)` loads and validates the saved index.
`index.select(...)` asks the model for a safe Python-like selection expression.
`selection_expression.py` parses only `key()`, `and`, `or`, `not`, parentheses,
and `none()` without Python `eval` or `exec`. It solves the program into truth
cubes, forms the paper's soft-union candidate set, and ranks candidates by exact
truth-set Hamming distance and required-key IDF. `compose_retrieval(...)` maps
opaque documents to original IDs and applies equal-weight RRF with default
`kappa=60`. Fusion is truncated to the matched native budget; ranked retrieval
and chronological answer-context IDs are both retained in the trace.

The LongMemEval runner resolves these IDs to raw session content when generating
answers. NER keys guide retrieval but are not substituted for
the raw answer context.

## Shared code and integration

`common.py` contains shared schemas, the model client protocol, JSON/hash helpers,
and LongMemEval corpus preparation and ID mapping utilities. Neither inference
nor shared utilities import the construction implementation.

`src/experiments/run_longmemeval.py` orchestrates both packages and retains its existing CLI.
All method imports now use `methods.*` directly; there is no top-level method
re-export module.
Run the existing regression suite from the repository root:

```bash
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m unittest discover -s src -v
```
