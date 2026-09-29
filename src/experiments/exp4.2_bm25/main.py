#!/usr/bin/env python3
"""Build and evaluate a deterministic BM25 retrieval baseline.

The normalized RepeatMem benchmark format has one corpus per indexed memory
collection and one or more questions in ``qa_pairs``.  This program builds a
separate Okapi BM25 index for every corpus, ranks its sessions for every
question, and persists both index statistics and scored retrieval results.

The saved ranked session IDs are deliberately independent of RepeatMem.  They
are a score-bearing native ranking that can later be fused with native or
RepeatMem rankings without re-running BM25.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
SCHEMA = "repeatmem.bm25-retrieval.v1"
EVALUATION_SCHEMA = "repeatmem.bm25-retrieval-evaluation.v1"
INDEX_SCHEMA = "repeatmem.bm25-index.v1"


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dedupe(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = str(value).strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def tokenize(text: Any) -> list[str]:
    return TOKEN_RE.findall(str(text or "").casefold())


def render_session(session: Any, session_id: str, date: str) -> str:
    """Turn normalized session content into the lexical BM25 document."""
    parts = [f"Session {session_id}"]
    if date:
        parts.append(str(date))
    if isinstance(session, str):
        parts.append(session)
    elif isinstance(session, list):
        for turn in session:
            if isinstance(turn, dict):
                role = str(turn.get("role") or "").strip()
                content = str(turn.get("content") or "").strip()
                if content:
                    parts.append(f"{role}: {content}" if role else content)
            elif turn is not None:
                parts.append(str(turn))
    elif session is not None:
        parts.append(str(session))
    return "\n".join(parts)


def question_views(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        corpus_id = str(entry.get("question_id") or "").strip()
        if not corpus_id:
            raise ValueError("Dataset corpus is missing question_id")
        pairs = entry.get("qa_pairs") or [entry]
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"qa_pairs must be a non-empty list: {corpus_id}")
        for pair in pairs:
            if not isinstance(pair, dict):
                raise ValueError(f"Invalid question in corpus {corpus_id}")
            question_id = str(pair.get("question_id") or entry.get("question_id") or "").strip()
            question = str(pair.get("question") or entry.get("question") or "").strip()
            if not question_id or not question:
                raise ValueError(f"Question ID/text missing in corpus {corpus_id}")
            if question_id in seen:
                raise ValueError(f"Duplicate question_id: {question_id}")
            seen.add(question_id)
            views.append({
                "question_id": question_id,
                "corpus_id": corpus_id,
                "benchmark": str(entry.get("benchmark") or "unknown"),
                "question": question,
                "question_date": str(pair.get("question_date") or entry.get("question_date") or "").strip(),
                "question_type": pair.get("question_type") or entry.get("question_type"),
                "answer_session_ids": dedupe(pair.get("answer_session_ids") or entry.get("answer_session_ids") or []),
            })
    return views


class BM25Index:
    def __init__(self, documents: list[dict[str, Any]], *, k1: float, b: float) -> None:
        if not documents:
            raise ValueError("Cannot build BM25 for an empty corpus")
        self.documents = documents
        self.k1, self.b = k1, b
        self.term_frequencies: list[Counter[str]] = [Counter(doc["tokens"]) for doc in documents]
        self.lengths = [len(doc["tokens"]) for doc in documents]
        self.average_length = sum(self.lengths) / len(self.lengths)
        self.document_frequency: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for document_index, frequencies in enumerate(self.term_frequencies):
            for term, frequency in frequencies.items():
                self.document_frequency[term] += 1
                self.postings[term].append((document_index, frequency))

    def rank(self, query: str, top_k: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        query_terms = dedupe(tokenize(query))
        scores: dict[int, float] = defaultdict(float)
        matched: dict[int, set[str]] = defaultdict(set)
        total_documents = len(self.documents)
        for term in query_terms:
            frequency = self.document_frequency.get(term, 0)
            if not frequency:
                continue
            # Robertson/Sparck Jones IDF, non-negative for deterministic lexical ranking.
            idf = math.log(1.0 + (total_documents - frequency + 0.5) / (frequency + 0.5))
            for document_index, term_frequency in self.postings[term]:
                length_ratio = self.lengths[document_index] / self.average_length
                denominator = term_frequency + self.k1 * (1.0 - self.b + self.b * length_ratio)
                scores[document_index] += idf * term_frequency * (self.k1 + 1.0) / denominator
                matched[document_index].add(term)
        ordered = sorted(range(total_documents), key=lambda index: (-scores[index], index))[:top_k]
        results = [
            {
                "document_id": self.documents[index]["document_id"],
                "bm25_score": scores[index],
                "matched_query_terms": sorted(matched[index]),
                "document_token_count": self.lengths[index],
            }
            for index in ordered
        ]
        return results, {
            "query_token_count": len(tokenize(query)),
            "unique_query_terms": query_terms,
            "matched_query_term_count": sum(term in self.document_frequency for term in query_terms),
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "document_count": len(self.documents),
            "average_document_length": self.average_length,
            "document_lengths": [
                {"document_id": doc["document_id"], "token_count": length}
                for doc, length in zip(self.documents, self.lengths)
            ],
            "document_frequency": dict(sorted(self.document_frequency.items())),
        }


def canonicalize_sessions(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the final occurrence of a duplicate session ID, as preparation does."""
    normalized: list[dict[str, Any]] = []
    for raw_entry in entries:
        entry = dict(raw_entry)
        corpus_id = str(entry.get("question_id") or "").strip()
        ids = entry.get("haystack_session_ids") or []
        sessions = entry.get("haystack_sessions") or []
        dates = entry.get("haystack_dates") or []
        if not (len(ids) == len(sessions) == len(dates)):
            raise ValueError(f"Invalid session fields for corpus {corpus_id!r}")
        final_position = {str(session_id): index for index, session_id in enumerate(ids)}
        selected = [index for index, session_id in enumerate(ids) if final_position[str(session_id)] == index]
        entry["haystack_session_ids"] = [ids[index] for index in selected]
        entry["haystack_sessions"] = [sessions[index] for index in selected]
        entry["haystack_dates"] = [dates[index] for index in selected]
        normalized.append(entry)
    return normalized


def build_indexes(entries: list[dict[str, Any]], *, k1: float, b: float) -> dict[str, BM25Index]:
    indexes: dict[str, BM25Index] = {}
    for entry in entries:
        corpus_id = str(entry.get("question_id") or "").strip()
        session_ids = entry.get("haystack_session_ids") or []
        sessions = entry.get("haystack_sessions") or []
        dates = entry.get("haystack_dates") or []
        if not (corpus_id and len(session_ids) == len(sessions) == len(dates)):
            raise ValueError(f"Invalid session fields for corpus {corpus_id!r}")
        documents = [
            {
                "document_id": str(session_id),
                "tokens": tokenize(render_session(session, str(session_id), str(date or ""))),
            }
            for session_id, session, date in zip(session_ids, sessions, dates)
        ]
        if len({doc["document_id"] for doc in documents}) != len(documents):
            raise ValueError(f"Duplicate session ID in corpus {corpus_id}")
        indexes[corpus_id] = BM25Index(documents, k1=k1, b=b)
    return indexes


def metrics_at_k(ranked: list[str], oracle: list[str], k: int) -> dict[str, Any]:
    retrieved, expected = dedupe(ranked)[:k], dedupe(oracle)
    expected_set = set(expected)
    hits = [item for item in retrieved if item in expected_set]
    dcg = sum(1.0 / math.log2(rank + 1) for rank, item in enumerate(retrieved, 1) if item in expected_set)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(expected)) + 1))
    recall = len(hits) / len(expected) if expected else None
    precision = len(hits) / len(retrieved) if retrieved else (1.0 if not expected else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else (0.0 if recall is not None else None)
    return {"recall_at_k": recall, "precision_at_k": precision, "f1_at_k": f1, "ndcg_at_k": dcg / ideal if ideal else None, "hit_session_ids": hits}


def evaluate(records: list[dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    summaries: dict[str, Any] = {
        "question_count": len(records),
        "questions_with_oracle": sum(bool(row["answer_session_ids"]) for row in records),
    }
    for k in ks:
        per_question = [
            metrics_at_k(row["ranked_document_ids"], row["answer_session_ids"], k)
            for row in records if row["answer_session_ids"]
        ]
        for metric in ("recall_at_k", "precision_at_k", "f1_at_k", "ndcg_at_k"):
            values = [float(result[metric]) for result in per_question if result[metric] is not None]
            summaries[f"mean_{metric.replace('_k', f'_{k}')}"] = fmean(values) if values else None
    return {
        "schema_version": EVALUATION_SCHEMA,
        "k_values": ks,
        "summary": summaries,
        "records": [
            {
                "question_id": row["question_id"], "corpus_id": row["corpus_id"],
                "benchmark": row["benchmark"], "question_type": row["question_type"],
                "oracle_session_ids": row["answer_session_ids"],
                "ranked_document_ids": row["ranked_document_ids"],
                "metrics_by_k": {
                    str(k): metrics_at_k(row["ranked_document_ids"], row["answer_session_ids"], k)
                    for k in ks
                },
            }
            for row in records
        ],
    }

def main() -> int:
    parser = argparse.ArgumentParser(description="Build and run a BM25 baseline on a normalized RepeatMem benchmark.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--evaluation-k", type=int, nargs="+", default=[1, 5, 10])
    args = parser.parse_args()
    if args.top_k <= 0 or args.k1 < 0 or not 0 <= args.b <= 1:
        raise ValueError("--top-k must be positive, --k1 non-negative, and --b in [0, 1]")
    ks = sorted(set(args.evaluation_k))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("--evaluation-k values must be positive")
    dataset_path = args.dataset.expanduser().resolve()
    entries = load_json(dataset_path)
    if isinstance(entries, dict):
        entries = entries.get("records", entries.get("data", entries))
    if not isinstance(entries, list):
        raise ValueError("Dataset must be a normalized JSON list")
    entries = canonicalize_sessions(entries)
    started = time.monotonic()
    indexes = build_indexes(entries, k1=args.k1, b=args.b)
    index_duration = time.monotonic() - started
    records = []
    for question in question_views(entries):
        index = indexes[question["corpus_id"]]
        query = question["question"]
        if question["question_date"]:
            query = f"{query}\nReference date: {question['question_date']}"
        results, query_trace = index.rank(query, min(args.top_k, len(index.documents)))
        ranked = [row["document_id"] for row in results]
        document_order = {doc["document_id"]: position for position, doc in enumerate(index.documents)}
        records.append({
            **question, "query": query, "ranked_document_ids": ranked,
            "chronological_document_ids": sorted(ranked, key=document_order.__getitem__),
            "ranking": results,
            "retrieval": {"retrieval_strategy": "okapi_bm25_v1", "k1": args.k1, "b": args.b, "retrieval_budget": len(ranked), **query_trace},
        })
    output_root = args.output_root.expanduser().resolve()
    index_payload = {"schema_version": INDEX_SCHEMA, "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "dataset": str(dataset_path), "dataset_sha256": file_hash(dataset_path), "k1": args.k1, "b": args.b, "index_build_duration_seconds": index_duration, "corpora": {corpus_id: index.manifest() for corpus_id, index in indexes.items()}}
    retrieval_payload = {"schema_version": SCHEMA, "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "baseline": "bm25", "dataset": str(dataset_path), "dataset_sha256": file_hash(dataset_path), "index": str((output_root / "bm25_index.json")), "index_build_duration_seconds": index_duration, "top_k": args.top_k, "k1": args.k1, "b": args.b, "records": records}
    evaluation_payload = evaluate(records, ks)
    evaluation_payload.update({"baseline": "bm25", "dataset": str(dataset_path), "dataset_sha256": file_hash(dataset_path), "retrieval": str(output_root / "retrieval.json")})
    write_json(output_root / "bm25_index.json", index_payload)
    write_json(output_root / "retrieval.json", retrieval_payload)
    write_json(output_root / "evaluation.json", evaluation_payload)
    print(json.dumps({"output_root": str(output_root), "corpus_count": len(indexes), "question_count": len(records), "index_build_duration_seconds": round(index_duration, 3), "mean_ndcg_at_10": evaluation_payload["summary"].get("mean_ndcg_at_10")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
