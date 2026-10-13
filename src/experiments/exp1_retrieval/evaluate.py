#!/usr/bin/env python3
"""Standalone evaluator for saved RepeatMem comparison retrieval artifacts.

This deliberately does not import the answer evaluator or MemoryData. It only
uses the normalized dataset's ``answer_session_ids`` as retrieval oracle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable


SCHEMA = "repeatmem.retrieval-evaluation.v1"
SUPPORTED_RETRIEVAL_SCHEMAS = {
    "repeatmem.baseline-retrieval.v1",
    "repeatmem.comparison-retrieval.v1",
    "repeatmem.fusion-retrieval.v1",
}
CONDITIONS = ("baseline", "baseline_repeatmem")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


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


def flatten_questions(dataset: Any) -> dict[str, dict[str, Any]]:
    """Read normalized LongMemEval, MemBench, and BEAM datasets locally."""
    if isinstance(dataset, dict):
        dataset = dataset.get("records", dataset.get("data", dataset))
    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a JSON list (or object with records/data).")
    questions: dict[str, dict[str, Any]] = {}
    for corpus in dataset:
        if not isinstance(corpus, dict):
            raise ValueError("Every dataset entry must be an object.")
        corpus_id = str(corpus.get("question_id") or "").strip()
        pairs = corpus.get("qa_pairs") or [corpus]
        if not isinstance(pairs, list):
            raise ValueError(f"qa_pairs must be a list: {corpus_id}")
        for pair in pairs:
            if not isinstance(pair, dict):
                raise ValueError(f"Invalid qa pair in corpus: {corpus_id}")
            question = dict(corpus)
            question.update(pair)
            question_id = str(question.get("question_id") or "").strip()
            if not question_id or question_id in questions:
                raise ValueError(f"Missing or duplicate question_id: {question_id!r}")
            question["corpus_id"] = corpus_id
            questions[question_id] = question
    return questions


def metrics_at_k(retrieved: Iterable[Any], oracle: Iterable[Any], k: int) -> dict[str, Any]:
    ranked, expected = dedupe(retrieved)[:k], dedupe(oracle)
    expected_set = set(expected)
    hits = [item for item in ranked if item in expected_set]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(ranked, start=1)
        if item in expected_set
    )
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(k, len(expected)) + 1)
    )
    recall = len(hits) / len(expected) if expected else None
    precision = len(hits) / len(ranked) if ranked else (1.0 if not expected else 0.0)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if recall is not None and precision + recall
        else (0.0 if recall is not None else None)
    )
    return {
        "k": k,
        "retrieved_session_ids": ranked,
        "oracle_session_ids": expected,
        "hit_session_ids": hits,
        "missed_oracle_session_ids": [item for item in expected if item not in hits],
        "recall_at_k": recall,
        "precision_at_k": precision,
        "f1_at_k": f1,
        "ndcg_at_k": dcg / ideal_dcg if ideal_dcg else None,
        "full_coverage_at_k": set(expected).issubset(ranked) if expected else None,
        "any_hit_at_k": bool(hits) if expected else None,
    }


def ranked_document_ids(result: dict[str, Any], condition: str) -> list[str]:
    """Return retrieval rank, never the chronological answer-context order.

    Current artifacts carry ``ranked_document_ids`` directly. Earlier v1
    artifacts only retained ranking in their nested trace and stored
    ``document_ids`` chronologically for answer prompting.
    """
    if result.get("ranked_document_ids") is not None:
        return dedupe(result["ranked_document_ids"])
    trace = result.get("retrieval") or {}
    if trace.get("fused_document_ids_within_budget") is not None:
        return dedupe(trace["fused_document_ids_within_budget"])
    if condition == "baseline":
        ranked = trace.get("baseline_fill_ranked_document_ids")
        if ranked is None:
            ranked = trace.get("raw_baseline_top_k_ranked_document_ids")
    else:
        # Legacy priority fusion: RepeatMem candidates first, then native
        # baseline candidates; cap to the recorded final retrieval budget.
        ranked = list(trace.get("repeatmem_document_ids_within_budget") or [])
        ranked += list(trace.get("baseline_fill_ranked_document_ids") or [])
        if trace.get("retrieval_budget") is not None:
            ranked = ranked[:int(trace["retrieval_budget"])]
    return dedupe(ranked if ranked is not None else result.get("document_ids", []))


def summarize(rows: list[dict[str, Any]], condition: str, ks: list[int]) -> dict[str, Any]:
    selected = [row["conditions"][condition] for row in rows]
    summary: dict[str, Any] = {
        "question_count": len(selected),
        "questions_with_oracle": sum(bool(row["oracle_session_ids"]) for row in selected),
        "questions_without_oracle": sum(not row["oracle_session_ids"] for row in selected),
    }
    for k in ks:
        scored = [row["metrics_by_k"][str(k)] for row in selected if row["oracle_session_ids"]]
        for metric in ("recall_at_k", "precision_at_k", "f1_at_k", "ndcg_at_k", "full_coverage_at_k", "any_hit_at_k"):
            values = [float(result[metric]) for result in scored if result[metric] is not None]
            summary[f"mean_{metric.replace('_k', f'_{k}')}"] = fmean(values) if values else None
        summary[f"full_coverage_count_at_{k}"] = sum(bool(result["full_coverage_at_k"]) for result in scored)
        summary[f"any_hit_count_at_{k}"] = sum(bool(result["any_hit_at_k"]) for result in scored)
    return summary


def evaluate(retrieval: dict[str, Any], questions: dict[str, dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    if retrieval.get("schema_version") not in SUPPORTED_RETRIEVAL_SCHEMAS:
        raise ValueError("Expected a RepeatMem baseline, comparison, or fusion retrieval artifact.")
    baseline_only = retrieval["schema_version"] == "repeatmem.baseline-retrieval.v1"
    condition_names = ("baseline",) if baseline_only else CONDITIONS
    rows, seen = [], set()
    for record in retrieval.get("records", []):
        question_id = str(record.get("question_id") or record.get("corpus_id") or "")
        if question_id not in questions:
            raise ValueError(f"Retrieval question is absent from dataset: {question_id}")
        if question_id in seen:
            raise ValueError(f"Duplicate retrieval question_id: {question_id}")
        seen.add(question_id)
        question = questions[question_id]
        oracle = dedupe(question.get("answer_session_ids") or [])
        conditions = {}
        for condition in condition_names:
            result = (
                {"ranked_document_ids": record.get("baseline_ranked_document_ids")}
                if baseline_only else (record.get("conditions") or {}).get(condition)
            )
            if not isinstance(result, dict):
                raise ValueError(f"Missing {condition} result for {question_id}")
            if baseline_only and result["ranked_document_ids"] is None:
                raise ValueError(f"Missing baseline ranking for {question_id}")
            ranked = ranked_document_ids(result, condition)
            conditions[condition] = {
                "oracle_session_ids": oracle,
                "ranked_document_ids": dedupe(ranked),
                "metrics_by_k": {str(k): metrics_at_k(ranked, oracle, k) for k in ks},
            }
        rows.append({
            "question_id": question_id,
            "corpus_id": str(record.get("corpus_id") or question.get("corpus_id") or ""),
            "benchmark": str(question.get("benchmark") or "longmemeval"),
            "question_type": question.get("question_type"),
            "conditions": conditions,
        })
    return {
        "schema_version": SCHEMA,
        "baseline": retrieval.get("baseline"),
        "k_values": ks,
        "record_count": len(rows),
        "summary": {condition: summarize(rows, condition, ks) for condition in condition_names},
        "records": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved RepeatMem retrieval.json without answer generation.")
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Defaults to the artifact's dataset field.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--allow-dataset-hash-mismatch", action="store_true")
    args = parser.parse_args()
    ks = sorted(set(args.k))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("All --k values must be positive.")
    retrieval_path = args.retrieval.expanduser().resolve()
    retrieval = load_json(retrieval_path)
    dataset_path = (args.dataset or Path(str(retrieval.get("dataset") or ""))).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    actual_hash = file_hash(dataset_path)
    if retrieval.get("dataset_sha256") and retrieval["dataset_sha256"] != actual_hash and not args.allow_dataset_hash_mismatch:
        raise ValueError("Dataset SHA-256 differs from retrieval artifact; use --allow-dataset-hash-mismatch to override.")
    payload = evaluate(retrieval, flatten_questions(load_json(dataset_path)), ks)
    payload.update({
        "dataset": str(dataset_path),
        "dataset_sha256": actual_hash,
        "retrieval": str(retrieval_path),
        "retrieval_sha256": file_hash(retrieval_path),
    })
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for condition, summary in payload["summary"].items():
        fields = [f"Recall@{k}={summary[f'mean_recall_at_{k}']!s}" for k in ks]
        fields += [f"F1@{k}={summary[f'mean_f1_at_{k}']!s}" for k in ks]
        fields += [f"nDCG@{k}={summary[f'mean_ndcg_at_{k}']!s}" for k in ks]
        fields += [f"FC@{k}={summary[f'mean_full_coverage_at_{k}']!s}" for k in ks]
        print(f"{payload['baseline']}\t{condition}\t" + "\t".join(fields))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
