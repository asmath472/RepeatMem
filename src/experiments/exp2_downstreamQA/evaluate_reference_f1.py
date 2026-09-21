#!/usr/bin/env python3
"""Score downloaded downstream-QA answers against benchmark references with F1."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any


BENCHMARKS = ("longmemeval", "beam", "membench")
BASELINES = (("lightmem", "LightMem"), ("a_mem", "A-Mem"), ("mem0", "Mem0"))


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize(text: Any) -> str:
    text = str(text or "").lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1(prediction: Any, reference: Any) -> dict[str, float]:
    predicted, expected = normalize(prediction).split(), normalize(reference).split()
    if not predicted or not expected:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    precision, recall = overlap / len(predicted), overlap / len(expected)
    return {"f1": 2 * precision * recall / (precision + recall), "precision": precision, "recall": recall}


def dataset_questions(dataset: Any) -> dict[str, dict[str, Any]]:
    if isinstance(dataset, dict):
        dataset = dataset.get("records", dataset.get("data", dataset))
    rows = {}
    for corpus in dataset:
        for pair in corpus.get("qa_pairs") or [corpus]:
            row = dict(corpus)
            row.update(pair)
            rows[str(row["question_id"])] = row
    return rows


def evaluate_pair(native_path: Path, rrf_path: Path) -> tuple[dict[str, Any], Path]:
    native, rrf = load(native_path), load(rrf_path)
    manifest = load(native_path.parent / "manifest.json")
    fusion = load(Path(manifest["fusion_retrieval"]))
    questions = dataset_questions(load(Path(fusion["dataset"])))
    native_rows = {str(row["question_id"]): row for row in native["records"] if row.get("prediction") is not None}
    rrf_rows = {str(row["question_id"]): row for row in rrf["records"] if row.get("prediction") is not None}
    question_ids = sorted(native_rows.keys() & rrf_rows.keys())
    records = []
    for question_id in question_ids:
        question = questions[question_id]
        reference = question.get("answer") or ""
        records.append({
            "question_id": question_id,
            "reference_answer": reference,
            "native": {"prediction": native_rows[question_id]["prediction"], **f1(native_rows[question_id]["prediction"], reference)},
            "repeatmem_rrf": {"prediction": rrf_rows[question_id]["prediction"], **f1(rrf_rows[question_id]["prediction"], reference)},
        })
    first = manifest["records"][0]
    summary = {}
    for condition in ("native", "repeatmem_rrf"):
        summary[condition] = {f"mean_{metric}": fmean(row[condition][metric] for row in records) if records else None for metric in ("f1", "precision", "recall")}
    payload = {"schema_version": "repeatmem.downstreamqa-reference-f1.v1", "generation_model": manifest.get("model"), "benchmark": first["benchmark"], "run": first["run"], "baseline": first["baseline"], "question_count": len(records), "summary": summary, "records": records}
    output = native_path.parent.parent / "f1-evaluation.json"
    write(output, payload)
    return payload, output


def value(payload: dict[str, Any] | None, condition: str) -> str:
    if payload is None:
        return "-"
    score = payload["summary"][condition]["mean_f1"]
    return "-" if score is None else f"{score * 100:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute reference-answer F1 for all downloaded native/RRF downstream-QA pairs.")
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", default="gpt-5-nano", help="Generation-model artifact directory to evaluate.")
    args = parser.parse_args()
    root = args.artifacts_root.expanduser().resolve() / "downstreamqa" / args.model
    evaluations = {}
    for native in sorted(root.glob("**/native/answers.json")):
        rrf = native.parent.parent / "repeatmem_rrf" / "answers.json"
        if not rrf.is_file():
            continue
        payload, output = evaluate_pair(native, rrf)
        evaluations[(payload["benchmark"], payload["baseline"])] = payload
        print(f"Wrote {output}")
    lines = [f"# Downstream-QA reference F1 (%): {args.model}", "", "| Method | LongMemEval | BEAM | MemBench |", "| --- | ---: | ---: | ---: |"]
    for baseline, label in BASELINES:
        for condition, row_name in (("native", label), ("repeatmem_rrf", "+ RepeatMem (ours)")):
            scores = [value(evaluations.get((benchmark, baseline)), condition) for benchmark in BENCHMARKS]
            lines.append("| " + row_name + " | " + " | ".join(scores) + " |")
    summary_path = root / "reference-f1-summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved table: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
