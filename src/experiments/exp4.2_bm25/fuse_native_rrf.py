#!/usr/bin/env python3
"""RRF-fuse saved BM25 rankings with a native baseline ranking."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from methods.meminference.fusion_algorithms import reciprocal_rank_fusion

BM25_SCHEMA = "repeatmem.bm25-retrieval.v1"
NATIVE_SCHEMA = "repeatmem.baseline-retrieval.v1"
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
    return {
        str(entry.get("question_id") or ""): {
            str(session_id): index for index, session_id in enumerate(entry.get("haystack_session_ids") or [])
        }
        for entry in dataset if isinstance(entry, dict)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="RRF-fuse a native baseline ranking with BM25.")
    parser.add_argument("--bm25-retrieval", type=Path, required=True)
    parser.add_argument("--native-retrieval", type=Path, required=True, help="baseline/<method>/retrieval.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, help="Defaults to the native retrieval depth")
    parser.add_argument("--rrf-kappa", type=float, default=60.0)
    args = parser.parse_args()
    bm25_path, native_path = args.bm25_retrieval.expanduser().resolve(), args.native_retrieval.expanduser().resolve()
    bm25, native = load_json(bm25_path), load_json(native_path)
    if bm25.get("schema_version") != BM25_SCHEMA:
        raise ValueError(f"Expected {BM25_SCHEMA}, got {bm25.get('schema_version')!r}")
    if native.get("schema_version") != NATIVE_SCHEMA:
        raise ValueError(f"Expected {NATIVE_SCHEMA}, got {native.get('schema_version')!r}")
    baseline = str(native.get("baseline") or "").strip()
    if not baseline:
        raise ValueError("Native retrieval has no baseline name")
    if native.get("dataset_sha256") != bm25.get("dataset_sha256"):
        raise ValueError("BM25 and native retrieval use different dataset hashes")
    dataset_path = Path(str(bm25.get("dataset") or "")).expanduser().resolve()
    if not dataset_path.is_file() or file_hash(dataset_path) != bm25.get("dataset_sha256"):
        raise ValueError("BM25 dataset is missing or hash-mismatched")
    orders = session_orders(load_json(dataset_path))
    bm25_rows = {str(row.get("question_id") or ""): row for row in bm25.get("records") or []}
    records = []
    for source in native.get("records") or []:
        question_id, corpus_id = str(source.get("question_id") or ""), str(source.get("corpus_id") or "")
        native_ranked = dedupe(source.get("baseline_ranked_document_ids") or [])
        bm25_ranked = dedupe((bm25_rows.get(question_id) or {}).get("ranked_document_ids") or [])
        if not native_ranked or not bm25_ranked:
            raise ValueError(f"Missing native or BM25 ranking for {question_id}")
        fused, details = reciprocal_rank_fusion(native_ranked, bm25_ranked, kappa=args.rrf_kappa)
        limit = min(args.top_k or len(native_ranked), len(native_ranked))
        if limit <= 0:
            raise ValueError("--top-k must be positive")
        selected = fused[:limit]
        order = orders.get(corpus_id, {})
        unknown = set(selected) - set(order)
        if unknown:
            raise ValueError(f"Unknown document IDs for {corpus_id}: {sorted(unknown)}")
        records.append({
            "question_id": question_id, "corpus_id": corpus_id, "baseline": baseline, "query": source.get("query"),
            "conditions": {
                "baseline": {"document_ids": sorted(native_ranked[:limit], key=order.__getitem__), "ranked_document_ids": native_ranked[:limit], "retrieval": {"retrieval_strategy": "raw_native_v1", "retrieval_budget": limit}},
                "baseline_repeatmem": {"document_ids": sorted(selected, key=order.__getitem__), "ranked_document_ids": selected, "retrieval": {
                    "retrieval_strategy": "native_bm25_equal_weight_rrf_v1", "rrf_kappa": args.rrf_kappa, "native_weight": 1.0, "bm25_weight": 1.0, "retrieval_budget": limit,
                    "native_ranked_document_ids": native_ranked, "bm25_ranked_document_ids": bm25_ranked, "fused_ranked_document_ids": fused,
                    "fused_document_ids_within_budget": selected, "fused_document_ids_excluded_by_budget": fused[limit:], "fusion_ranking": details,
                }},
            },
        })
    output = args.output.expanduser().resolve()
    payload = {
        "schema_version": FUSION_SCHEMA, "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "baseline": baseline,
        "dataset": str(dataset_path), "dataset_sha256": file_hash(dataset_path), "bm25_retrieval": str(bm25_path), "bm25_retrieval_sha256": file_hash(bm25_path),
        "native_retrieval": str(native_path), "native_retrieval_sha256": file_hash(native_path), "rrf_kappa": args.rrf_kappa, "records": records,
    }
    write_json(output, payload)
    print(json.dumps({"output": str(output), "baseline": baseline, "record_count": len(records)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
