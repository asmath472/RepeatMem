#!/usr/bin/env python3
"""Generate five non-RRF rank-fusion retrieval artifacts.

Input is the raw comparison retrieval artifact used by exp1_retrieval/fuse.py.
All methods are equal-weight and rank-only: Borda, CombSUM, CombMNZ,
Rank-Biased Centroid (RBC), and Condorcet/Copeland.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

RAW_SCHEMA = "repeatmem.comparison-retrieval.v1"
FUSION_SCHEMA = "repeatmem.fusion-retrieval.v1"
ALGORITHMS = ("borda", "combsum", "combmnz", "rbc", "condorcet")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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
        raise ValueError("Dataset must be a normalized JSON list.")
    return {
        str(corpus.get("question_id") or ""): {
            str(session_id): index
            for index, session_id in enumerate(corpus.get("haystack_session_ids") or [])
        }
        for corpus in dataset if isinstance(corpus, dict)
    }


def baseline_ranking(result: dict[str, Any]) -> list[str]:
    trace = result.get("retrieval") or {}
    return dedupe(result.get("ranked_document_ids") or trace.get("native_ranked_document_ids") or trace.get("baseline_fill_ranked_document_ids") or trace.get("raw_baseline_top_k_ranked_document_ids") or result.get("document_ids") or [])


def repeatmem_ranking(result: dict[str, Any]) -> list[str]:
    trace = result.get("retrieval") or {}
    return dedupe(trace.get("repeatmem_linked_document_ids") or trace.get("repeatmem_document_ids_within_budget") or [])


def build_rows(rankings: Sequence[Sequence[str]]) -> tuple[list[dict[str, Any]], list[dict[str, int]], list[int]]:
    clean = [dedupe(ranking) for ranking in rankings]
    candidates = dedupe(item for ranking in clean for item in ranking)
    maps = [{item: rank for rank, item in enumerate(ranking, 1)} for ranking in clean]
    rows = []
    for first_seen, item in enumerate(candidates):
        ranks = [mapping[item] for mapping in maps if item in mapping]
        rows.append({"document_id": item, "native_rank": maps[0].get(item), "repeatmem_rank": maps[1].get(item), "ranking_count": len(ranks), "best_rank": min(ranks), "first_seen": first_seen})
    return rows, maps, [len(ranking) for ranking in clean]


def order(rows: list[dict[str, Any]], score_key: str) -> tuple[list[str], list[dict[str, Any]]]:
    rows.sort(key=lambda row: (-float(row[score_key]), -int(row["ranking_count"]), int(row["best_rank"]), int(row["first_seen"]), str(row["document_id"])))
    return [str(row["document_id"]) for row in rows], rows


def borda(rankings: Sequence[Sequence[str]], **_: Any) -> tuple[list[str], list[dict[str, Any]]]:
    rows, maps, lengths = build_rows(rankings)
    for row in rows:
        item = row["document_id"]
        row["borda_score"] = sum(length - mapping[item] + 1 for length, mapping in zip(lengths, maps) if item in mapping)
    return order(rows, "borda_score")


def normalized_position(rank: int, length: int) -> float:
    return 1.0 if length <= 1 else (length - rank) / (length - 1)


def combsum(rankings: Sequence[Sequence[str]], **_: Any) -> tuple[list[str], list[dict[str, Any]]]:
    rows, maps, lengths = build_rows(rankings)
    for row in rows:
        item = row["document_id"]
        scores = [normalized_position(mapping[item], length) for length, mapping in zip(lengths, maps) if item in mapping]
        row["normalized_rank_scores"] = scores
        row["combsum_score"] = sum(scores)
    return order(rows, "combsum_score")


def combmnz(rankings: Sequence[Sequence[str]], **_: Any) -> tuple[list[str], list[dict[str, Any]]]:
    rows, maps, lengths = build_rows(rankings)
    for row in rows:
        item = row["document_id"]
        scores = [normalized_position(mapping[item], length) for length, mapping in zip(lengths, maps) if item in mapping]
        row["normalized_rank_scores"] = scores
        row["combsum_score"] = sum(scores)
        row["combmnz_score"] = row["combsum_score"] * len(scores)
    return order(rows, "combmnz_score")


def rbc(rankings: Sequence[Sequence[str]], *, rbc_phi: float, **_: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if not 0.0 < rbc_phi < 1.0:
        raise ValueError("--rbc-phi must be strictly between 0 and 1")
    rows, maps, _ = build_rows(rankings)
    for row in rows:
        item = row["document_id"]
        values = [(1.0 - rbc_phi) * rbc_phi ** (mapping[item] - 1) for mapping in maps if item in mapping]
        row.update(rbc_phi=rbc_phi, rbc_contributions=values, rbc_score=sum(values))
    return order(rows, "rbc_score")


def condorcet(rankings: Sequence[Sequence[str]], **_: Any) -> tuple[list[str], list[dict[str, Any]]]:
    rows, maps, lengths = build_rows(rankings)
    candidates = [str(row["document_id"]) for row in rows]
    for row in rows:
        wins = losses = ties = 0
        for opponent in candidates:
            if row["document_id"] == opponent:
                continue
            vote = sum((mapping.get(row["document_id"], length + 1) < mapping.get(opponent, length + 1)) - (mapping.get(row["document_id"], length + 1) > mapping.get(opponent, length + 1)) for mapping, length in zip(maps, lengths))
            if vote > 0:
                wins += 1
            elif vote < 0:
                losses += 1
            else:
                ties += 1
        row.update(copeland_score=wins - losses, pairwise_wins=wins, pairwise_losses=losses, pairwise_ties=ties)
    return order(rows, "copeland_score")


FUSIONS = {"borda": borda, "combsum": combsum, "combmnz": combmnz, "rbc": rbc, "condorcet": condorcet}


def retrieval_budget(raw: dict[str, Any], trace: dict[str, Any], baseline: list[str], requested: int | None) -> int:
    if requested is not None:
        if requested <= 0:
            raise ValueError("--top-k must be positive")
        return min(requested, len(baseline))
    return min(int(trace.get("retrieval_budget", raw.get("top_k", len(baseline)))), len(baseline))


def make_payload(raw: dict[str, Any], raw_path: Path, dataset_path: Path, orders: dict[str, dict[str, int]], algorithm: str, top_k: int | None, rbc_phi: float) -> dict[str, Any]:
    records = []
    for raw_record in raw.get("records", []):
        conditions = raw_record.get("conditions") or {}
        native, repeatmem = conditions.get("baseline"), conditions.get("baseline_repeatmem")
        question_id = raw_record.get("question_id")
        if not isinstance(native, dict) or not isinstance(repeatmem, dict):
            raise ValueError(f"Both raw conditions are required: {question_id}")
        baseline, repeatmem_ranked = baseline_ranking(native), repeatmem_ranking(repeatmem)
        if not baseline:
            raise ValueError(f"Raw baseline ranking is empty: {question_id}")
        fused, detail = FUSIONS[algorithm]((baseline, repeatmem_ranked), rbc_phi=rbc_phi)
        raw_trace = repeatmem.get("retrieval") or {}
        limit = retrieval_budget(raw, raw_trace, baseline, top_k)
        selected = fused[:limit]
        corpus_id = str(raw_record.get("corpus_id") or "")
        chronological_order = orders.get(corpus_id, {})
        unknown = set(selected) - set(chronological_order)
        if unknown:
            raise ValueError(f"Fused IDs missing from dataset corpus {corpus_id}: {sorted(unknown)}")
        chronological = sorted(selected, key=chronological_order.__getitem__)
        trace = {
            "retrieval_strategy": f"{algorithm}_rank_fusion_v1", "algorithm": algorithm,
            "algorithm_parameters": {"rbc_phi": rbc_phi} if algorithm == "rbc" else {},
            "native_weight": 1.0, "repeatmem_weight": 1.0, "retrieval_budget": limit,
            "native_ranked_document_ids": baseline, "repeatmem_ranked_document_ids": repeatmem_ranked,
            "fused_ranked_document_ids": fused, "fused_document_ids_within_budget": selected,
            "fused_document_ids_excluded_by_budget": fused[limit:], "fusion_ranking": detail,
            "final_chronological_document_ids": chronological,
        }
        records.append({
            "question_id": question_id, "corpus_id": corpus_id, "baseline": raw.get("baseline"), "query": raw_record.get("query"), "raw_selection_trace": raw_record.get("selection_trace"),
            "conditions": {
                "baseline": {"document_ids": sorted(baseline[:limit], key=chronological_order.__getitem__), "ranked_document_ids": baseline[:limit], "retrieval": {"retrieval_strategy": "raw_native_v1", "retrieval_budget": limit}},
                "baseline_repeatmem": {"document_ids": chronological, "ranked_document_ids": selected, "retrieval": trace},
            },
        })
    return {
        "schema_version": FUSION_SCHEMA, "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "baseline": raw.get("baseline"),
        "dataset": str(dataset_path), "dataset_sha256": file_hash(dataset_path), "raw_retrieval": str(raw_path), "raw_retrieval_sha256": file_hash(raw_path),
        "fusion_algorithm": algorithm, "fusion_parameters": {"rbc_phi": rbc_phi} if algorithm == "rbc" else {}, "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate five non-RRF rank-fusion retrieval artifacts.")
    parser.add_argument("--raw-retrieval", type=Path, required=True, help="Raw comparison/<baseline>/retrieval.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Writes <algorithm>_retrieval.json here")
    parser.add_argument("--dataset", type=Path, help="Defaults to the raw artifact dataset field.")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--top-k", type=int, help="Final budget; defaults to the raw artifact budget.")
    parser.add_argument("--rbc-phi", type=float, default=0.8, help="RBC persistence in (0, 1); default: 0.8")
    args = parser.parse_args()
    if not 0.0 < args.rbc_phi < 1.0:
        raise ValueError("--rbc-phi must be strictly between 0 and 1")
    raw_path = args.raw_retrieval.expanduser().resolve()
    raw = load_json(raw_path)
    if raw.get("schema_version") != RAW_SCHEMA:
        raise ValueError(f"Expected {RAW_SCHEMA}, got {raw.get('schema_version')!r}")
    dataset_path = (args.dataset or Path(str(raw.get("dataset") or ""))).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    orders = session_orders(load_json(dataset_path))
    for algorithm in args.algorithms:
        payload = make_payload(raw, raw_path, dataset_path, orders, algorithm, args.top_k, args.rbc_phi)
        output = args.output_dir.expanduser().resolve() / f"{algorithm}_retrieval.json"
        write_json(output, payload)
        print(json.dumps({"algorithm": algorithm, "output": str(output), "record_count": len(payload["records"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
