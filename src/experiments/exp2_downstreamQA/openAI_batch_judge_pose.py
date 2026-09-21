#!/usr/bin/env python3
"""Create order-balanced LLM-as-a-Judge Batch requests for native vs RRF answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "gpt-5-mini"
SYSTEM = """You are an expert evaluator. Compare two answers to the same question using only the supplied reference answer. Do not use external knowledge. Judge factual correctness before style. An answer that contradicts or invents facts beyond the reference must not win."""


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def questions(dataset: Any) -> dict[str, dict[str, Any]]:
    result = {}
    for corpus in dataset.get("records", dataset.get("data", dataset)) if isinstance(dataset, dict) else dataset:
        for pair in corpus.get("qa_pairs") or [corpus]:
            row = dict(corpus)
            row.update(pair)
            result[str(row["question_id"])] = row
    return result


def prompt(question: str, reference: str, answer_1: str, answer_2: str) -> str:
    return f"""--- Goal ---
Evaluate Answer 1 and Answer 2 for the question below. The reference answer is the only factual authority.

--- Criteria ---
- Comprehensiveness: correct coverage of the aspects required by the question and reference.
- Diversity: coverage of distinct relevant facts or perspectives from the reference, without redundancy or unsupported additions.
- Empowerment: whether the answer gives the reader a correct, usable basis for an informed judgment.

For each criterion and Overall Winner, select exactly "Answer 1", "Answer 2". Explain briefly and identify material factual errors or omissions.

Question:
{question}

Reference answer:
{reference}

Answer 1:
{answer_1}

Answer 2:
{answer_2}

Evaluate both answers. Output your evaluation in the following **JSON format**:
{{
  "Comprehensiveness": {{ "Winner": "[Answer 1 or Answer 2]", "Explanation": "..." }},
  "Diversity": {{ "Winner": "[Answer 1 or Answer 2]", "Explanation": "..." }},
  "Empowerment": {{ "Winner": "[Answer 1 or Answer 2]", "Explanation": "..." }},
  "Overall Winner": {{ "Winner": "[Answer 1 or Answer 2]", "Explanation": "..." }}
}}
"""


def submit(request_file: Path, metadata: dict[str, str]) -> dict[str, str]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    uploaded = client.files.create(file=request_file.open("rb"), purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h", metadata=metadata)
    return {"batch_id": batch.id, "input_file_id": uploaded.id, "status": batch.status}


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an LLM-as-a-Judge Batch for native vs RRF answers.")
    parser.add_argument("--native-answers", type=Path, required=True)
    parser.add_argument("--rrf-answers", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI judge model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--reasoning-effort", default="minimal")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    native, rrf = load(args.native_answers), load(args.rrf_answers)
    native_rows = {str(row["question_id"]): row for row in native["records"] if row.get("prediction") is not None}
    rrf_rows = {str(row["question_id"]): row for row in rrf["records"] if row.get("prediction") is not None}
    common = sorted(native_rows.keys() & rrf_rows.keys())
    if not common:
        raise ValueError("No completed question pairs are shared by native and RRF answers.")
    manifest_path = args.native_answers.parent / "manifest.json"
    manifest = load(manifest_path)
    fusion = load(Path(manifest["fusion_retrieval"]))
    dataset = load(Path(fusion["dataset"]))
    by_question = questions(dataset)
    requests, records = [], []
    for question_id in common:
        item = by_question[question_id]
        short = digest(question_id)[:16]
        answers = {
            "native": str(native_rows[question_id]["prediction"]),
            "repeatmem_rrf": str(rrf_rows[question_id]["prediction"]),
        }
        # Each pair is judged in both display orders.  The download stage maps
        # Answer 1/2 back to native/RRF before reporting the combined result.
        for order, answer_1, answer_2 in (
            ("native_first", "native", "repeatmem_rrf"),
            ("repeatmem_first", "repeatmem_rrf", "native"),
        ):
            text = prompt(str(item.get("question") or ""), str(item.get("answer") or ""), answers[answer_1], answers[answer_2])
            custom_id = f"judge-{args.benchmark[:12]}-{args.run[:16]}-{args.baseline[:12]}-{order[:6]}-{short}"
            body: dict[str, Any] = {"model": args.model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], "response_format": {"type": "json_object"}, "max_completion_tokens": 1024}
            if args.reasoning_effort:
                body["reasoning_effort"] = args.reasoning_effort
            requests.append({"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body})
            records.append({"custom_id": custom_id, "question_id": question_id, "benchmark": args.benchmark, "run": args.run, "baseline": args.baseline, "display_order": order, "answer_1": answer_1, "answer_2": answer_2, "native_answer_sha256": digest(answers["native"]), "rrf_answer_sha256": digest(answers["repeatmem_rrf"])})
    root = args.output_root.expanduser().resolve()
    request_file = root / "judge-requests.jsonl"
    manifest_file = root / "judge-manifest.json"
    request_file.parent.mkdir(parents=True, exist_ok=True)
    request_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests), encoding="utf-8")
    output = {"schema_version": "repeatmem.llm-judge-manifest.v2", "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "model": args.model, "comparison_protocol": "order_balanced_two_pass", "native_answers": str(args.native_answers.resolve()), "rrf_answers": str(args.rrf_answers.resolve()), "request_file": str(request_file), "records": records}
    write(manifest_file, output)
    result: dict[str, Any] = {"requests": len(records), "request_file": str(request_file), "manifest": str(manifest_file)}
    if args.submit:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY before submitting.")
        result["batch"] = submit(request_file, {"benchmark": args.benchmark, "baseline": args.baseline, "kind": "llm_judge", "judge_model": args.model})
        write(root / "judge-batch.json", {**result["batch"], "manifest": str(manifest_file), "request_file": str(request_file)})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
