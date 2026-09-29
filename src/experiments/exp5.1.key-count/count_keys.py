"""Count RepeatMem NER keys and source tokens in LongMemEval-S and TREC-COVID.

LongMemEval is split into user and assistant text for the same canonical sessions.
TREC-COVID uses the `text` field only. Successful documents are checkpointed in
SQLite; individual NER requests use RepeatMem's validated JSON cache.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from experiments.run_longmemeval import OpenAIClient  # noqa: E402
from methods.common import canonical_longmemeval_sessions, file_hash, stable_hash  # noqa: E402
from methods.memconstruct.openie import (  # noqa: E402
    BuildConfig,
    RepeatIndexBuilder,
    anchored_entities,
    ner_messages,
    normalize_phrase,
    parse_ner_response,
    session_chunks,
)


def source_documents(args: argparse.Namespace) -> Iterator[dict[str, Any]]:
    entries = json.loads(args.longmemeval.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("LongMemEval source must be a JSON list")
    if args.max_longmemeval_corpora:
        entries = entries[: args.max_longmemeval_corpora]
    sessions: list[tuple[str, str, Any, str]] = []
    for entry in entries:
        corpus_id = str(entry["question_id"])
        canonical, _ = canonical_longmemeval_sessions(entry)
        for position, (turns, _, date) in enumerate(canonical, 1):
            sessions.append((corpus_id, f"S{position:04d}", turns, date))
    if args.longmemeval_sample_size:
        if len(sessions) < args.longmemeval_sample_size:
            raise ValueError(
                f"Only {len(sessions)} LongMemEval sessions available for a "
                f"sample of {args.longmemeval_sample_size}"
            )
        sessions = random.Random(args.sample_seed).sample(
            sessions, args.longmemeval_sample_size
        )
    for corpus_id, document_id, turns, date in sessions:
        for role, source_role in (("user", "user"), ("agent", "assistant")):
            utterances = [
                str(turn.get("content") or "")
                for turn in turns
                if isinstance(turn, dict)
                and str(turn.get("role") or "").casefold() == source_role
                and str(turn.get("content") or "").strip()
            ]
            yield {
                "dataset": "LongMemEval-S",
                "role": role,
                "corpus_id": corpus_id,
                "document_id": document_id,
                "date": date,
                "utterances": utterances,
            }

    from datasets import load_dataset

    trec = load_dataset(
        "BeIR/trec-covid", "corpus", split="corpus", streaming=True,
        revision=args.trec_revision,
    )
    if args.trec_sample_size:
        # Reservoir sampling gives every streamed document the same selection
        # probability without loading the full TREC-COVID corpus into memory.
        rng = random.Random(args.sample_seed)
        selected: list[dict[str, Any]] = []
        population = 0
        for position, row in enumerate(tqdm(trec, desc="Sampling TREC-COVID", unit="document"), 1):
            if args.max_trec_documents and position > args.max_trec_documents:
                break
            population += 1
            if len(selected) < args.trec_sample_size:
                selected.append(row)
            else:
                replacement = rng.randrange(population)
                if replacement < args.trec_sample_size:
                    selected[replacement] = row
        if population < args.trec_sample_size:
            raise ValueError(
                f"Only {population} TREC-COVID documents available for a "
                f"sample of {args.trec_sample_size}"
            )
        trec_rows = selected
    else:
        trec_rows = islice(trec, args.max_trec_documents) if args.max_trec_documents else trec
    for row in trec_rows:
        yield {
            "dataset": "TREC-COVID",
            "role": "text",
            "corpus_id": "trec-covid",
            "document_id": str(row["_id"]),
            "date": "",
            "utterances": [str(row.get("text") or "")],
        }


def prepare_db(path: Path, signature: str) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    old = db.execute("SELECT value FROM metadata WHERE name='signature'").fetchone()
    if old and old[0] != signature:
        raise ValueError("Output database belongs to a different input or configuration; choose another OUT")
    db.execute("INSERT OR IGNORE INTO metadata VALUES ('signature', ?)", (signature,))
    db.execute("""CREATE TABLE IF NOT EXISTS documents (
        dataset TEXT NOT NULL, role TEXT NOT NULL, corpus_id TEXT NOT NULL,
        document_id TEXT NOT NULL, tokens INTEGER NOT NULL,
        key_mentions INTEGER NOT NULL, document_keys INTEGER NOT NULL,
        chunks INTEGER NOT NULL, rejected_keys INTEGER NOT NULL,
        PRIMARY KEY (dataset, role, corpus_id, document_id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS corpus_keys (
        dataset TEXT NOT NULL, role TEXT NOT NULL, corpus_id TEXT NOT NULL,
        normalized_key TEXT NOT NULL,
        PRIMARY KEY (dataset, role, corpus_id, normalized_key))""")
    db.commit()
    return db


def extract_document(
    doc: dict[str, Any], builder: RepeatIndexBuilder, tokenizer: Any,
) -> tuple[dict[str, Any], list[str]]:
    # Count the raw role text, before RepeatMem's character chunking/truncation.
    raw_text = "\n\n".join(doc["utterances"])
    tokens = len(tokenizer.encode(raw_text, add_special_tokens=False))
    adapted = {
        "document_id": doc["document_id"],
        "date": doc["date"],
        "user_utterances": doc["utterances"],
    }
    keys: set[str] = set()
    mentions = rejected = 0
    chunks = (
        session_chunks(adapted, builder.config.max_session_chars)
        if any(value.strip() for value in doc["utterances"])
        else []
    )
    for chunk in chunks:
        cache_id = stable_hash({
            "dataset": doc["dataset"], "role": doc["role"],
            "corpus_id": doc["corpus_id"], "document_id": doc["document_id"],
            "source_id": chunk["source_id"], "text": chunk["user_text"],
        })
        cache = builder.artifact_root / doc["dataset"] / doc["role"] / cache_id[:2] / f"{cache_id}.json"
        raw_entities, _, _, skipped = builder._validated_call(
            cache,
            stage="repeatmem_ner_key_generation",
            messages=ner_messages(chunk),
            max_completion_tokens=builder.config.ner_max_completion_tokens,
            parser=parse_ner_response,
        )
        if skipped:
            # A model failure must never be reported as a real zero-key result.
            cache.unlink(missing_ok=True)
            raise RuntimeError(f"NER failed for {doc['dataset']}/{doc['corpus_id']}/{doc['document_id']} ({doc['role']})")
        accepted, invalid = anchored_entities(raw_entities, chunk["user_text"])
        mentions += len(accepted)
        rejected += len(invalid)
        keys.update(key for phrase in accepted if (key := normalize_phrase(phrase)))
    return ({
        "dataset": doc["dataset"], "role": doc["role"],
        "corpus_id": doc["corpus_id"], "document_id": doc["document_id"],
        "tokens": tokens, "key_mentions": mentions, "document_keys": len(keys),
        "chunks": len(chunks), "rejected_keys": rejected,
    }, sorted(keys))


def save_batch(db: sqlite3.Connection, results: list[tuple[dict[str, Any], list[str]]]) -> None:
    with db:
        for row, keys in results:
            db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", tuple(row.values()))
            db.executemany(
                "INSERT OR IGNORE INTO corpus_keys VALUES (?, ?, ?, ?)",
                ((row["dataset"], row["role"], row["corpus_id"], key) for key in keys),
            )


def write_reports(db: sqlite3.Connection, output: Path, config: dict[str, Any]) -> None:
    corpus_rows = db.execute("""SELECT d.dataset, d.role, d.corpus_id,
        COUNT(*), SUM(d.tokens), SUM(d.key_mentions), SUM(d.document_keys),
        SUM(d.chunks), SUM(d.rejected_keys),
        (SELECT COUNT(*) FROM corpus_keys k WHERE k.dataset=d.dataset
         AND k.role=d.role AND k.corpus_id=d.corpus_id)
        FROM documents d GROUP BY d.dataset, d.role, d.corpus_id
        ORDER BY d.dataset, d.role, d.corpus_id""").fetchall()
    fields = ["dataset", "role", "corpus_id", "documents", "tokens", "key_mentions",
              "document_keys_sum", "chunks", "rejected_keys", "unique_corpus_keys"]
    with (output / "per_corpus.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(corpus_rows)

    grouped: dict[tuple[str, str], list[tuple[Any, ...]]] = {}
    for row in corpus_rows:
        grouped.setdefault((row[0], row[1]), []).append(row)
    summary = []
    for (dataset, role), rows in grouped.items():
        total_docs = sum(row[3] for row in rows)
        total_tokens = sum(row[4] for row in rows)
        total_mentions = sum(row[5] for row in rows)
        total_doc_keys = sum(row[6] for row in rows)
        total_corpus_keys = sum(row[9] for row in rows)
        summary.append({
            "dataset": dataset, "role": role, "corpora": len(rows),
            "documents": total_docs, "tokens": total_tokens,
            "key_mentions": total_mentions, "document_keys_sum": total_doc_keys,
            "unique_corpus_keys_sum": total_corpus_keys,
            "tokens_per_corpus": total_tokens / len(rows),
            "keys_per_corpus": total_corpus_keys / len(rows),
            "tokens_per_document": total_tokens / total_docs,
            "keys_per_document": total_doc_keys / total_docs,
            "keys_per_1000_tokens": 1000 * total_doc_keys / total_tokens if total_tokens else 0,
        })
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]) if summary else [])
        writer.writeheader()
        writer.writerows(summary)
    lines = [
        "# RepeatMem NER key count vs. corpus tokens", "",
        "| Dataset | Role / field | Corpora | Documents | Total tokens | Key mentions | Sum of unique keys per corpus | Mean tokens / corpus | Mean keys / corpus | Mean tokens / document | Mean keys / document |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['dataset']} | {row['role']} | {row['corpora']:,} | {row['documents']:,} | "
            f"{row['tokens']:,} | {row['key_mentions']:,} | {row['unique_corpus_keys_sum']:,} | "
            f"{row['tokens_per_corpus']:,.1f} | {row['keys_per_corpus']:,.1f} | "
            f"{row['tokens_per_document']:,.1f} | {row['keys_per_document']:,.1f} |"
        )
    lines += [
        "", "`unique keys per corpus` means distinct keys after RepeatMem phrase normalization and anchoring; "
        "the total sums these counts across corpora. `key mentions` counts accepted chunk-level phrases "
        "before cross-chunk deduplication. TREC-COVID is one corpus, and only its `text` field is used.",
        "LongMemEval user and agent rows contain the same sampled canonical sessions; "
        "the per-corpus mean covers only corpora represented in the sample. "
        "Empty role text counts as zero tokens.",
        "Token counts use the selected tokenizer on raw role text, without special tokens. "
        "NER uses RepeatMem's production prompt and chunking, including its character truncation rule.",
        "", "## Configuration", "", "```json", json.dumps(config, ensure_ascii=False, indent=2), "```", "",
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--longmemeval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trec-revision", default="main")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--reasoning-effort", default="minimal")
    parser.add_argument("--max-session-chars", type=int, default=12000)
    parser.add_argument("--ner-max-completion-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--provider", choices=("openai", "vllm"), default="openai")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-longmemeval-corpora", type=int, default=0)
    parser.add_argument("--max-trec-documents", type=int, default=0)
    parser.add_argument("--longmemeval-sample-size", type=int, default=1000)
    parser.add_argument("--trec-sample-size", type=int, default=1000)
    parser.add_argument("--sample-seed", type=int, default=42)
    args = parser.parse_args()
    if any(n < 0 for n in (
        args.max_longmemeval_corpora, args.max_trec_documents,
        args.longmemeval_sample_size, args.trec_sample_size,
    )):
        parser.error("dataset limits and sample sizes must be nonnegative")
    if not args.longmemeval.is_file():
        parser.error(f"LongMemEval input not found: {args.longmemeval}")
    key = os.environ.get(args.api_key_env, "").strip()
    if not key:
        parser.error(f"set {args.api_key_env} before running")
    if args.provider == "vllm" and not args.base_url:
        parser.error("--base-url is required for vllm")
    from transformers import AutoTokenizer

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "longmemeval": str(args.longmemeval.resolve()),
        "longmemeval_sha256": file_hash(args.longmemeval),
        "trec_dataset": "BeIR/trec-covid", "trec_subset": "corpus", "trec_split": "corpus",
        "trec_revision": args.trec_revision, "trec_field": "text",
        "tokenizer": args.tokenizer, "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_session_chars": args.max_session_chars,
        "ner_max_completion_tokens": args.ner_max_completion_tokens,
        "max_longmemeval_corpora": args.max_longmemeval_corpora,
        "max_trec_documents": args.max_trec_documents,
        "longmemeval_sample_size": args.longmemeval_sample_size,
        "trec_sample_size": args.trec_sample_size,
        "sample_seed": args.sample_seed,
        "provider": args.provider, "base_url": args.base_url,
    }
    db = prepare_db(output / "counts.sqlite", stable_hash(config))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    client = OpenAIClient(api_key=key, base_url=args.base_url, provider=args.provider, retries=2)
    builder = RepeatIndexBuilder(
        client,
        BuildConfig(
            extractor_model=args.model, extractor_reasoning_effort=args.reasoning_effort,
            max_session_chars=args.max_session_chars,
            ner_max_completion_tokens=args.ner_max_completion_tokens,
            workers=args.workers,
        ),
        artifact_root=output / "ner-cache",
    )
    pending: list[dict[str, Any]] = []
    completed = 0
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool, tqdm(unit="document") as progress:
            for doc in source_documents(args):
                exists = db.execute(
                    "SELECT 1 FROM documents WHERE dataset=? AND role=? AND corpus_id=? AND document_id=?",
                    (doc["dataset"], doc["role"], doc["corpus_id"], doc["document_id"]),
                ).fetchone()
                if exists:
                    progress.update(1)
                    continue
                pending.append(doc)
                if len(pending) >= args.workers * 4:
                    results = list(pool.map(lambda item: extract_document(item, builder, tokenizer), pending))
                    save_batch(db, results)
                    completed += len(results)
                    progress.update(len(results))
                    pending.clear()
            if pending:
                results = list(pool.map(lambda item: extract_document(item, builder, tokenizer), pending))
                save_batch(db, results)
                completed += len(results)
                progress.update(len(results))
        write_reports(db, output, config)
        print(f"Completed {completed} new documents. Table: {output / 'summary.md'}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
