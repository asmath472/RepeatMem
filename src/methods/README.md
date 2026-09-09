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
two-call protocol to every session chunk independently:

1. One-shot named-entity recognition produces `named_entities[]`.
2. A one-shot triple prompt receives the chunk and those entities and produces
   `(subject, predicate, object)` triples.
3. Triple subjects and objects are case-folded, punctuation is replaced with
   spaces, and whitespace is collapsed.
4. Exact normalized strings are aggregated into document postings. A row is
   retained only when it occurs in at least two distinct documents by default.

There is no embedding candidate stage, semantic entity merge, connected-component
clustering, or LLM finalization. Raw and parsed OpenIE outputs, normalization
audit rows, the inverted index, and cache traces are persisted. Invalid response
schemas are retried and are never saved as valid caches.

## Inference

```python
from methods.meminference import RepeatIndex, compose_retrieval
```

`RepeatIndex.load(path)` loads and validates the saved index.
`index.select(...)` selects entity IDs for a query using the model client.
`compose_retrieval(...)` expands postings, maps opaque IDs to original document
IDs, prioritizes RepeatMem documents, fills remaining slots from baseline top-k,
and returns chronological document IDs with a retrieval trace.

The LongMemEval runner resolves these IDs to raw session content when generating
answers. OpenIE phrases and triples guide retrieval but are not substituted for
the raw answer context.

## Shared code and integration

`common.py` contains shared schemas, the model client protocol, JSON/hash helpers,
and LongMemEval corpus preparation and ID mapping utilities. Neither inference
nor shared utilities import the construction implementation.

`src/run_longmemeval.py` orchestrates both packages and retains its existing CLI.
All method imports now use `methods.*` directly; there is no top-level method
re-export module.
Run the existing regression suite from the repository root:

```bash
/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python -m unittest discover -s src -v
```
