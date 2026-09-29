# Exp. 5.1: RepeatMem NER keys versus corpus tokens

From the repository root, set the model API key and run:

```bash
export OPENAI_API_KEY=YOUR_KEY
bash bash/exp5.1-key-count.sh
```

The default run samples 1,000 canonical LongMemEval-S sessions uniformly
across the dataset, then processes the user and assistant text of the **same**
sessions separately (1,000 role documents each). It also selects 1,000
documents uniformly from the `BeIR/trec-covid` `corpus` split by reservoir
sampling. Only the `text` field is used; the TREC `title` field is excluded.
The seed defaults to 42, so reruns select the same records. The default token
counter is the Qwen3-30B-A3B-Instruct-2507
tokenizer; change it with `TOKENIZER=...` if needed. The NER model defaults to
`gpt-5-mini`, matching the RepeatMem construction default.

For a smaller trial or the full datasets, use separate output directories:

```bash
OUT=artifacts/exp5.1-small LONGMEMEVAL_SAMPLE_SIZE=10 TREC_SAMPLE_SIZE=10 \
  bash bash/exp5.1-key-count.sh
OUT=artifacts/exp5.1-full LONGMEMEVAL_SAMPLE_SIZE=0 TREC_SAMPLE_SIZE=0 \
  bash bash/exp5.1-key-count.sh
```

For an OpenAI-compatible local server, set `PROVIDER=vllm`, `BASE_URL`,
`MODEL`, and `API_KEY_ENV`. Use a different `OUT` whenever input, model, or
tokenizer settings change. The default Python is the existing `memory-bench`
environment; override it with `RM_PY`.

Outputs in `OUT`:

- `summary.md`: a ready-to-use comparison table and experiment configuration.
- `summary.csv`: dataset and role totals and averages.
- `per_corpus.csv`: one row per LongMemEval corpus and role; one TREC-COVID row.
- `counts.sqlite`: durable per-document counts and normalized key sets.
- `ner-cache/`: RepeatMem's validated per-chunk model responses.

The code calls RepeatMem's `session_chunks`, `ner_messages`,
`parse_ner_response`, `anchored_entities`, `normalize_phrase`, and
`RepeatIndexBuilder._validated_call`. The same production NER prompt is used
for user and assistant text; its wording refers to a "user's memory passage"
even for the assistant comparison. A key must appear in the input passage.
`unique_corpus_keys` counts distinct normalized phrases in each corpus;
`key_mentions` counts accepted phrases per NER chunk before cross-chunk
deduplication. Tokens are counted on raw text joined with blank lines, without
special tokens. In contrast, RepeatMem NER may truncate a single utterance
longer than `MAX_SESSION_CHARS`; this difference is intentional and is
recorded in the table metadata.

LongMemEval sessions are deduplicated with the same canonicalization function
used by RepeatMem construction. TREC-COVID is treated as one corpus of text
documents. Reservoir sampling scans the full TREC split before making its
1,000 selected NER requests. The SQLite database and NER cache make reruns
resumable. A failed
model request stops the run; rerun the same command after resolving the error.
