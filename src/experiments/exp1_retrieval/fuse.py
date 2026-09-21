#!/usr/bin/env python3
"""Fuse saved raw baseline and RepeatMem rankings with equal-weight RRF."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from methods.meminference.fusion_algorithms import reciprocal_rank_fusion


RAW_SCHEMA = "repeatmem.comparison-retrieval.v1"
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
    seen: set[str] = set()
    result = []
    for value in values:
        item = str(value).strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def session_orders(dataset: Any) -> dict[str, dict[str, int]]:
    """Build corpus-local chronological ordering from a normalized dataset."""
    if isinstance(dataset, dict):
        dataset = dataset.get("records", dataset.get("data", dataset))
    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a normalized JSON list.")
    orders = {}
    for corpus in dataset:
        if not isinstance(corpus, dict):
            continue
        corpus_id = str(corpus.get("question_id") or "")
        ids = corpus.get("haystack_session_ids") or []
        orders[corpus_id] = {str(session_id): index for index, session_id in enumerate(ids)}
    return orders


def baseline_ranking(result: dict[str, Any]) -> list[str]:
    trace = result.get("retrieval") or {}
    return dedupe(
        result.get("ranked_document_ids")
        or trace.get("native_ranked_document_ids")
        or trace.get("baseline_fill_ranked_document_ids")
        or trace.get("raw_baseline_top_k_ranked_document_ids")
        or result.get("document_ids")
        or []
    )


def repeatmem_ranking(result: dict[str, Any]) -> list[str]:
    trace = result.get("retrieval") or {}
    # linked IDs preserve the selector's full ranking.  The older
    # *_within_budget field may already have been truncated by the old
    # RepeatMem-first implementation, so it is deliberately only a fallback.
    return dedupe(
        trace.get("repeatmem_linked_document_ids")
        or trace.get("repeatmem_document_ids_within_budget")
        or []
    )


def retrieval_budget(raw: dict[str, Any], trace: dict[str, Any], baseline: list[str], requested: int | None) -> int:
    if requested is not None:
        if requested <= 0:
            raise ValueError("--top-k must be positive")
        return min(requested, len(baseline))
    configured = trace.get("retrieval_budget", raw.get("top_k", len(baseline)))
    return min(int(configured), len(baseline))


def main() -> int:
    parser = argparse.ArgumentParser(description="Fuse a saved raw comparison retrieval artifact with equal-weight RRF.")
    parser.add_argument("--raw-retrieval", type=Path, required=True, help="Raw comparison/<baseline>/retrieval.json")
    parser.add_argument("--output", type=Path, required=True, help="fusion/<baseline>/retrieval.json")
    parser.add_argument("--dataset", type=Path, help="Defaults to the raw artifact's dataset field.")
    parser.add_argument("--rrf-kappa", type=float, default=60.0)
    parser.add_argument("--top-k", type=int, help="Final budget; defaults to the raw artifact budget.")
    args = parser.parse_args()

    raw_path = args.raw_retrieval.expanduser().resolve()
    raw = load_json(raw_path)
    if raw.get("schema_version") != RAW_SCHEMA:
        raise ValueError(f"Expected {RAW_SCHEMA}, got {raw.get('schema_version')!r}")
    dataset_path = (args.dataset or Path(str(raw.get("dataset") or ""))).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    orders = session_orders(load_json(dataset_path))

    records = []
    for raw_record in raw.get("records", []):
        conditions = raw_record.get("conditions") or {}
        raw_baseline = conditions.get("baseline")
        raw_repeatmem = conditions.get("baseline_repeatmem")
        if not isinstance(raw_baseline, dict) or not isinstance(raw_repeatmem, dict):
            raise ValueError(f"Both raw conditions are required: {raw_record.get('question_id')}")
        baseline = baseline_ranking(raw_baseline)
        repeatmem = repeatmem_ranking(raw_repeatmem)
        if not baseline:
            raise ValueError(f"Raw baseline ranking is empty: {raw_record.get('question_id')}")
        fused, details = reciprocal_rank_fusion(baseline, repeatmem, kappa=args.rrf_kappa)
        raw_trace = raw_repeatmem.get("retrieval") or {}
        budget = retrieval_budget(raw, raw_trace, baseline, args.top_k)
        fused_within_budget = fused[:budget]
        corpus_id = str(raw_record.get("corpus_id") or "")
        order = orders.get(corpus_id, {})
        unknown = set(fused_within_budget) - set(order)
        if unknown:
            raise ValueError(f"Fused document IDs missing from dataset corpus {corpus_id}: {sorted(unknown)}")
        chronological = sorted(fused_within_budget, key=order.__getitem__)
        fusion_trace = {
            "retrieval_strategy": "equal_weight_rrf_v1",
            "rrf_kappa": args.rrf_kappa,
            "native_weight": 1.0,
            "repeatmem_weight": 1.0,
            "retrieval_budget": budget,
            "native_ranked_document_ids": baseline,
            "repeatmem_ranked_document_ids": repeatmem,
            "fused_ranked_document_ids": fused,
            "fused_document_ids_within_budget": fused_within_budget,
            "fused_document_ids_excluded_by_budget": fused[budget:],
            "fusion_ranking": details,
            "final_chronological_document_ids": chronological,
            "raw_repeatmem_selection_trace": {
                key: raw_trace.get(key)
                for key in (
                    "selection_language", "selection_expression", "selected_entity_ids",
                    "referenced_entity_ids", "repeatmem_linked_opaque_document_ids",
                    "repeatmem_linked_document_ids", "repeatmem_ranking",
                )
            },
        }
        records.append({
            "question_id": raw_record.get("question_id"),
            "corpus_id": corpus_id,
            "baseline": raw.get("baseline"),
            "query": raw_record.get("query"),
            "raw_selection_trace": raw_record.get("selection_trace"),
            "conditions": {
                "baseline": {
                    "document_ids": sorted(baseline[:budget], key=order.__getitem__),
                    "ranked_document_ids": baseline[:budget],
                    "retrieval": {"retrieval_strategy": "raw_native_v1", "retrieval_budget": budget},
                },
                "baseline_repeatmem": {
                    "document_ids": chronological,
                    "ranked_document_ids": fused_within_budget,
                    "retrieval": fusion_trace,
                },
            },
        })

    output = args.output.expanduser().resolve()
    payload = {
        "schema_version": FUSION_SCHEMA,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "baseline": raw.get("baseline"),
        "dataset": str(dataset_path),
        "dataset_sha256": file_hash(dataset_path),
        "raw_retrieval": str(raw_path),
        "raw_retrieval_sha256": file_hash(raw_path),
        "rrf_kappa": args.rrf_kappa,
        "records": records,
    }
    write_json(output, payload)
    print(json.dumps({"output": str(output), "baseline": payload["baseline"], "record_count": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
