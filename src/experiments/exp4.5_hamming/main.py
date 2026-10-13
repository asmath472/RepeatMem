#!/usr/bin/env python3
"""Offline 2x2 execution ablation from saved Hamming distances and IDF scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
BENCH_DIRS = {
    "longmemeval": "longmemeval",
    "beam": "beam/100K-all",
    "membench": "membench/smoke-aggregative",
}
BASELINES = ("a_mem", "mem0", "lightmem")
VARIANTS = {
    "strict_no_idf": "Strict w/o IDF",
    "strict_idf": "Strict w/ IDF",
    "hamming_no_idf": "Hamming w/o IDF",
    "hamming_idf": "Hamming w/ IDF",
}
METRICS = ("recall_at_10_pct", "ndcg_at_10_pct", "fc_at_10_pct")


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def records_by_id(payload: dict[str, Any], path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for row in payload["records"]:
        qid = str(row["question_id"])
        if not qid or qid in result:
            raise ValueError(f"Missing or duplicate question ID in {path}: {qid!r}")
        result[qid] = row
    if not result:
        raise ValueError(f"No saved records: {path}")
    return result


def rank_variants(trace: dict[str, Any]) -> dict[str, list[str]]:
    """Vary only strict filtering and IDF; break ties by opaque document ID.

    Saved ranking_details contain the minimum Hamming distance to the compiled
    program's truth set and the sum of matched positive keys' smoothed IDFs.
    Strict candidates have distance zero. For Hamming, distance is the first
    sort key; when enabled, descending IDF is the next sort key.
    """
    details = trace["repeatmem_ranking"]
    opaque = trace["repeatmem_linked_opaque_document_ids"]
    original = trace["repeatmem_linked_document_ids"]
    if not (len(details) == len(opaque) == len(original)):
        raise ValueError("Saved ranking details and linked IDs have different lengths")
    if len(set(opaque)) != len(opaque) or len(set(original)) != len(original):
        raise ValueError("Saved linked document IDs must be unique")
    if [row["document_id"] for row in details] != opaque:
        raise ValueError("Saved ranking details do not align with linked document IDs")
    mapping = dict(zip(opaque, original))
    for row in details:
        distance = row["truth_set_distance"]
        if type(distance) is not int or distance < 0:
            raise ValueError(f"Invalid saved Hamming distance: {distance!r}")
        if not math.isfinite(row["idf_sum"]) or row["idf_sum"] < 0:
            raise ValueError("Invalid saved IDF sum")
        if row["strict_boolean_match"] != (distance == 0):
            raise ValueError("Saved strict-match flag disagrees with Hamming distance")
    rankings = {}
    for variant in VARIANTS:
        strict = variant.startswith("strict")
        use_idf = variant in {"strict_idf", "hamming_idf"}
        candidates = [row for row in details if not strict or row["truth_set_distance"] == 0]
        candidates.sort(key=lambda row: (
            row["truth_set_distance"],
            -row["idf_sum"] if use_idf else 0,
            row["document_id"],
        ))
        rankings[variant] = [mapping[row["document_id"]] for row in candidates]
    if rankings["hamming_idf"] != original:
        raise ValueError("Hamming w/ IDF does not reproduce the saved full ranking")
    return rankings


def metrics(ranking: list[str], gold: list[str], budget: int) -> dict[str, Any]:
    """Keep the existing execution table's matched-budget normalization."""
    top, expected = dedupe(ranking)[:budget], set(gold)
    dcg = sum(1 / math.log2(i + 1) for i, doc in enumerate(top, 1) if doc in expected)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(budget, len(expected)) + 1))
    return {
        "budget": budget,
        "gold_count": len(expected),
        "retrieved_document_ids": top,
        "recall_at_10_pct": 100 * len(set(top) & expected) / len(expected) if expected else None,
        "ndcg_at_10_pct": 100 * dcg / ideal if ideal else None,
        "fc_at_10_pct": 100 * float(expected.issubset(top)) if expected else None,
    }


def run_pair(artifacts: Path, benchmark: str, baseline: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = artifacts / BENCH_DIRS[benchmark]
    full_path = root / "comparison-truth-distance-idf" / baseline / "retrieval.json"
    oracle_path = root / "retrieval-evaluation" / baseline / "retrieval.json"
    noidf_path = root / "comparison-truth-distance" / baseline / "retrieval.json"
    full, oracle = read_json(full_path), read_json(oracle_path)
    if full.get("schema_version") != "repeatmem.comparison-retrieval.v1":
        raise ValueError(f"Unexpected retrieval schema: {full_path}")
    if oracle.get("schema_version") != "repeatmem.retrieval-evaluation.v1":
        raise ValueError(f"Unexpected evaluation schema: {oracle_path}")
    if not full.get("dataset_sha256") or full["dataset_sha256"] != oracle.get("dataset_sha256"):
        raise ValueError(f"Dataset hashes differ: {full_path} / {oracle_path}")
    if full.get("baseline") != baseline or oracle.get("baseline") != baseline:
        raise ValueError(f"Baseline mismatch: {benchmark}/{baseline}")
    saved, answers = records_by_id(full, full_path), records_by_id(oracle, oracle_path)
    if saved.keys() != answers.keys():
        raise ValueError(f"Saved query IDs differ: {benchmark}/{baseline}")
    noidf = records_by_id(read_json(noidf_path), noidf_path) if noidf_path.is_file() else None
    if noidf is not None and noidf.keys() != saved.keys():
        raise ValueError(f"No-IDF query IDs differ: {benchmark}/{baseline}")
    rows = []
    for qid, record in saved.items():
        conditions = record["conditions"]
        trace = conditions["baseline_repeatmem"]["retrieval"]
        if not trace.get("selection_expression"):
            raise ValueError(f"Missing saved query program: {qid}")
        rankings = rank_variants(trace)
        if noidf is not None:
            other = noidf[qid]["conditions"]["baseline_repeatmem"]["retrieval"]
            if other["selection_expression"] != trace["selection_expression"]:
                raise ValueError(f"IDF and no-IDF query programs differ: {qid}")
            if rankings["hamming_no_idf"] != other["repeatmem_linked_document_ids"]:
                raise ValueError(f"Hamming w/o IDF does not reproduce the saved ranking: {qid}")
        native_trace = conditions["baseline"]["retrieval"]
        native = native_trace.get("raw_baseline_top_k_ranked_document_ids")
        if native is None:
            native = native_trace.get("baseline_fill_ranked_document_ids")
        if native is None:
            raise ValueError(f"Missing native retrieval rank: {qid}")
        budget = min(10, len(dedupe(native)))
        if budget == 0:
            raise ValueError(f"Empty native ranking: {qid}")
        gold = answers[qid]["conditions"]["baseline"]["oracle_session_ids"]
        for variant, ranking in rankings.items():
            rows.append({"benchmark": benchmark, "baseline": baseline, "variant": variant,
                         "question_id": qid, "selection_expression": trace["selection_expression"],
                         "candidate_count": len(ranking), **metrics(ranking, gold, budget)})
    return rows, {"benchmark": benchmark, "baseline": baseline, "full_retrieval": str(full_path),
                  "oracle_evaluation": str(oracle_path), "dataset_sha256": full["dataset_sha256"],
                  "saved_no_idf_validated": noidf is not None, "query_count": len(saved)}


def summarize(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["benchmark"], row["baseline"], row["variant"])].append(row)
    summary = []
    for (benchmark, baseline, variant), queries in groups.items():
        scored = [row for row in queries if row["gold_count"]]
        if not scored:
            raise ValueError(f"No queries with an oracle: {benchmark}/{baseline}")
        summary.append({"benchmark": benchmark, "baseline": baseline, "variant": variant,
                        "query_count": len(queries), "scored_query_count": len(scored),
                        **{key: fmean(row[key] for row in scored) for key in METRICS}})
    overall = []
    for variant, label in VARIANTS.items():
        combinations = [row for row in summary if row["variant"] == variant]
        overall.append({"variant": variant, "execution": label, "combination_count": len(combinations),
                        **{key: fmean(row[key] for row in combinations) for key in METRICS}})
    return summary, overall


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_latex(overall: list[dict[str, Any]]) -> str:
    best = {key: max(row[key] for row in overall) for key in METRICS}
    lines = [r"\begin{table}[t]", r"\centering", r"\renewcommand{\arraystretch}{1.05}",
             r"\resizebox{\columnwidth}{!}{", r"\begin{tabular}{lrrr}", r"\toprule",
             r"Execution & Recall@10 & nDCG@10 & FC@10 \\", r"\midrule"]
    for row in overall:
        values = [rf"\textbf{{{row[key]:.2f}}}" if math.isclose(row[key], best[key], abs_tol=1e-9)
                  else f"{row[key]:.2f}" for key in METRICS]
        lines.append(row["execution"] + " & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", "}", r"\caption{",
                  "Ablation of compiled-query execution and IDF-based specificity.",
                  f"We report the mean performance across the {overall[0]['combination_count']} benchmark--baseline combinations.",
                  "Strict execution admits only documents satisfying the complete compiled query program.",
                  "Hamming execution admits partial matches and ranks documents by their minimum Hamming distance to the program's truth set.",
                  "When enabled, IDF-based specificity ranks documents within the same distance; otherwise ties are resolved by document ID.",
                  "}", r"\label{tab:execution-ablation}", r"\end{table}", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts/exp4.5_hamming")
    parser.add_argument("--benchmarks", nargs="+", choices=tuple(BENCH_DIRS), default=list(BENCH_DIRS))
    parser.add_argument("--baselines", nargs="+", choices=BASELINES, default=list(BASELINES))
    args = parser.parse_args()
    rows, inputs = [], []
    for benchmark in dict.fromkeys(args.benchmarks):
        for baseline in dict.fromkeys(args.baselines):
            queries, source = run_pair(args.artifacts_root.expanduser().resolve(), benchmark, baseline)
            rows.extend(queries)
            inputs.append(source)
    summary, overall = summarize(rows)
    output = args.output_root.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "overall.csv", overall)
    (output / "results.json").write_text(json.dumps({
        "schema_version": "repeatmem.exp4.5-hamming.v1", "llm_or_embedding_calls": 0,
        "inputs": inputs, "fusion": "none; RepeatMem execution candidates only",
        "budget": "B_q = min(10, number of unique native documents)",
        "ndcg_normalization": "IDCG uses min(B_q, number of gold documents), as in Exp4.3",
        "averaging": "mean over oracle-bearing queries per combination, then equal mean over combinations",
        "summary": summary, "overall": overall, "records": rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "table.tex").write_text(render_latex(overall), encoding="utf-8")
    print("| Execution | Recall@10 | nDCG@10 | FC@10 |")
    print("|---|---:|---:|---:|")
    for row in overall:
        print(f"| {row['execution']} | " + " | ".join(f"{row[key]:.2f}" for key in METRICS) + " |")
    print(f"Saved results and LaTeX table to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
