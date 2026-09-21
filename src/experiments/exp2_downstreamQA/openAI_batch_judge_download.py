#!/usr/bin/env python3
"""Download and parse a pairwise LLM-as-a-Judge OpenAI Batch."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


VALID_WINNERS = {"Answer 1", "Answer 2", "Tie"}


def verdict_winner(row: dict[str, Any]) -> str:
    winner = ((row.get("evaluation") or {}).get("Overall Winner") or {}).get("Winner")
    return winner if winner in VALID_WINNERS else "invalid"


def mapped_winner(row: dict[str, Any]) -> str:
    """Map display-position winners back to the compared retrieval condition."""
    winner = verdict_winner(row)
    if winner == "invalid" or winner == "Tie":
        return winner
    answer_key = "answer_1" if winner == "Answer 1" else "answer_2"
    condition = row.get(answer_key)
    return condition if condition in {"native", "repeatmem_rrf"} else "invalid"


def aggregate_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine both display orders into condition-level votes and outcomes."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["question_id"])].append(row)
    vote_totals: Counter[str] = Counter()
    paired_outcomes: Counter[str] = Counter()
    by_order: dict[str, Counter[str]] = defaultdict(Counter)
    comparisons = []
    for question_id, judgements in sorted(groups.items()):
        votes: Counter[str] = Counter()
        for judgement in judgements:
            mapped = mapped_winner(judgement)
            votes[mapped] += 1
            vote_totals[mapped] += 1
            by_order[str(judgement.get("display_order") or "native_first")][mapped] += 1
        if votes["native"] > votes["repeatmem_rrf"]:
            outcome = "native"
        elif votes["repeatmem_rrf"] > votes["native"]:
            outcome = "repeatmem_rrf"
        elif votes["invalid"] == len(judgements):
            outcome = "invalid"
        else:
            outcome = "Tie"
        paired_outcomes[outcome] += 1
        first = judgements[0]
        comparisons.append({
            "question_id": question_id,
            "benchmark": first.get("benchmark"),
            "run": first.get("run"),
            "baseline": first.get("baseline"),
            "native_answer_sha256": first.get("native_answer_sha256"),
            "rrf_answer_sha256": first.get("rrf_answer_sha256"),
            "votes": {key: votes[key] for key in ("native", "repeatmem_rrf", "Tie", "invalid")},
            "outcome": outcome,
            "judgements": judgements,
        })
    summary = {
        "question_pair_count": len(comparisons),
        "judge_call_count": len(rows),
        "condition_vote_totals": {key: vote_totals[key] for key in ("native", "repeatmem_rrf", "Tie", "invalid")},
        "paired_outcomes": {key: paired_outcomes[key] for key in ("native", "repeatmem_rrf", "Tie", "invalid")},
        "votes_by_display_order": {
            order: {key: counts[key] for key in ("native", "repeatmem_rrf", "Tie", "invalid")}
            for order, counts in sorted(by_order.items())
        },
    }
    return comparisons, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Download an LLM-as-a-Judge Batch and join JSON verdicts to its manifest.")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    from openai import OpenAI
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before downloading.")
    manifest_path = args.manifest.expanduser().resolve()
    root = manifest_path.parent
    manifest = load(manifest_path)
    metadata = {row["custom_id"]: row for row in manifest["records"]}
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    batch = client.batches.retrieve(args.batch_id)
    batch_dict = batch.model_dump(mode="json")
    write(root / "judge-batch-status.json", batch_dict)
    result: dict[str, Any] = {"batch_id": args.batch_id, "status": batch.status}
    if batch.output_file_id:
        text = client.files.content(batch.output_file_id).read().decode("utf-8")
        (root / "judge-output.jsonl").write_text(text, encoding="utf-8")
        rows, seen = [], set()
        for line in text.splitlines():
            item = json.loads(line)
            custom_id = item["custom_id"]
            if custom_id not in metadata:
                raise ValueError(f"Batch output custom_id is absent from manifest: {custom_id}")
            seen.add(custom_id)
            content = (((item.get("response") or {}).get("body") or {}).get("choices") or [{}])[0].get("message", {}).get("content", "")
            try:
                verdict = json.loads(content)
            except json.JSONDecodeError:
                verdict = None
            rows.append({**metadata[custom_id], "evaluation": verdict, "error": item.get("error"), "raw_response": item.get("response")})
        for custom_id, row in metadata.items():
            if custom_id not in seen:
                rows.append({**row, "evaluation": None, "error": {"message": "No output row returned for this request."}, "raw_response": None})
        comparisons, summary = aggregate_rows(rows)
        answers = {"schema_version": "repeatmem.llm-judge-results.v2", "comparison_protocol": manifest.get("comparison_protocol", "single_order"), "batch_id": args.batch_id, "batch_status": batch.status, "records": comparisons, "raw_judgements": rows, "summary": summary}
        write(root / "judge-results.json", answers)
        result.update({"results": str(root / "judge-results.json"), "summary": answers["summary"]})
    if batch.error_file_id:
        error = client.files.content(batch.error_file_id).read()
        (root / "judge-errors.jsonl").write_bytes(error)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
