#!/usr/bin/env python3
"""Fuse a saved BM25 ranking with an existing RepeatMem ranking using RRF."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from methods.meminference.fusion_algorithms import reciprocal_rank_fusion

BM25_SCHEMA = "repeatmem.bm25-retrieval.v1"
COMPARISON_SCHEMA = "repeatmem.comparison-retrieval.v1"
FUSION_SCHEMA = "repeatmem.fusion-retrieval.v1"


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


def session_orders(dataset: Any) -> dict[str, dict[str, int]]:
    if isinstance(dataset, dict):
        dataset = dataset.get("records", dataset.get("data", dataset))
    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a normalized JSON list")
    orders = {}
    for corpus in dataset:
        if not isinstance(corpus, dict):
            continue
        corpus_id = str(corpus.get("question_id") or "")
        ids = corpus.get("haystack_session_ids") or []
        # LongMemEval source data can repeat a session ID; retain final position.
        orders[corpus_id] = {str(session_id): index for index, session_id in enumerate(ids)}
    return orders


def repeatmem_ranking(record: dict[str, Any]) -> list[str]:
    condition = (record.get("conditions") or {}).get("baseline_repeatmem") or {}
    trace = condition.get("retrieval") or {}
    return dedupe(trace.get("repeatmem_linked_document_ids") or trace.get("repeatmem_document_ids_within_budget") or [])


def main() -> int:
    parser = argparse.ArgumentParser(description="RRF-fuse BM25 rankings with saved RepeatMem rankings.")
    parser.add_argument("--bm25-retrieval", type=Path, required=True)
    parser.add_argument("--repeatmem-comparison", type=Path, required=True, help="Existing comparison/<baseline>/retrieval.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, help="Defaults to BM25 retrieval depth.")
    parser.add_argument("--rrf-kappa", type=float, default=60.0)
    args = parser.parse_args()
    bm25_path = args.bm25_retrieval.expanduser().resolve()
    repeatmem_path = args.repeatmem_comparison.expanduser().resolve()
    bm25, comparison = load_json(bm25_path), load_json(repeatmem_path)
    if bm25.get("schema_version") != BM25_SCHEMA:
        raise ValueError(f"Expected {BM25_SCHEMA}, got {bm25.get('schema_version')!r}")
    if comparison.get("schema_version") != COMPARISON_SCHEMA:
        raise ValueError(f"Expected {COMPARISON_SCHEMA}, got {comparison.get('schema_version')!r}")
    dataset_path = Path(str(bm25.get("dataset") or "")).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"BM25 dataset not found: {dataset_path}")
    if comparison.get("dataset_sha256") and comparison["dataset_sha256"] != bm25.get("dataset_sha256"):
        raise ValueError("BM25 and RepeatMem comparison use different dataset hashes")
    if file_hash(dataset_path) != bm25.get("dataset_sha256"):
        raise ValueError("BM25 dataset hash no longer matches its retrieval artifact")
    orders = session_orders(load_json(dataset_path))
    source = {str(row.get("question_id") or ""): row for row in comparison.get("records") or []}
    records = []
    for row in bm25.get("records") or []:
        question_id, corpus_id = str(row.get("question_id") or ""), str(row.get("corpus_id") or "")
        native = dedupe(row.get("ranked_document_ids") or [])
        if not native or question_id not in source:
            raise ValueError(f"Missing BM25 or RepeatMem ranking for {question_id}")
        repeatmem = repeatmem_ranking(source[question_id])
        fused, details = reciprocal_rank_fusion(native, repeatmem, kappa=args.rrf_kappa)
        limit = min(args.top_k or len(native), len(native))
        if limit <= 0:
            raise ValueError("--top-k must be positive")
        selected = fused[:limit]
        order = orders.get(corpus_id, {})
        unknown = set(selected) - set(order)
        if unknown:
            raise ValueError(f"Unknown document IDs for {corpus_id}: {sorted(unknown)}")
        records.append({
            "question_id": question_id, "corpus_id": corpus_id, "baseline": "bm25", "query": row.get("query"),
            "conditions": {
                "baseline": {
                    "document_ids": sorted(native[:limit], key=order.__getitem__),
                    "ranked_document_ids": native[:limit],
                    "retrieval": {"retrieval_strategy": "okapi_bm25_v1", "retrieval_budget": limit},
                },
                "baseline_repeatmem": {
                    "document_ids": sorted(selected, key=order.__getitem__), "ranked_document_ids": selected,
                    "retrieval": {
                        "retrieval_strategy": "bm25_repeatmem_equal_weight_rrf_v1", "rrf_kappa": args.rrf_kappa,
                        "native_weight": 1.0, "repeatmem_weight": 1.0, "retrieval_budget": limit,
                        "native_ranked_document_ids": native, "repeatmem_ranked_document_ids": repeatmem,
                        "fused_ranked_document_ids": fused, "fused_document_ids_within_budget": selected,
                        "fused_document_ids_excluded_by_budget": fused[limit:], "fusion_ranking": details,
                    },
                },
            },
        })
    payload = {
        "schema_version": FUSION_SCHEMA,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "baseline": "bm25", "dataset": str(dataset_path), "dataset_sha256": file_hash(dataset_path),
        "bm25_retrieval": str(bm25_path), "bm25_retrieval_sha256": file_hash(bm25_path),
        "repeatmem_comparison": str(repeatmem_path), "repeatmem_comparison_sha256": file_hash(repeatmem_path),
        "rrf_kappa": args.rrf_kappa, "records": records,
    }
    output = args.output.expanduser().resolve()
    write_json(output, payload)
    print(json.dumps({"output": str(output), "record_count": len(records), "rrf_kappa": args.rrf_kappa}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
