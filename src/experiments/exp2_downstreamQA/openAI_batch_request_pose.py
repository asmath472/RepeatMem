#!/usr/bin/env python3
"""Create OpenAI Batch JSONL requests for native and RRF-fused downstream QA.

The program creates two independently submittable request files from one
``fusion/<baseline>/retrieval.json`` artifact: ``native`` and
``repeatmem_rrf``.  Each file has a companion manifest that maps its stable
OpenAI ``custom_id`` values back to the question, retrieval artifact, ranked
session IDs, and prompt hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


FUSION_SCHEMA = "repeatmem.fusion-retrieval.v1"
DEFAULT_MODEL = "gpt-6-luna"
SYSTEM_PROMPT = """You are a highly precise analytical assistant. Answer the question strictly based ONLY on the provided Context below.

Strict Guidelines:
1. Maximum Precision: Be concise. Do not add conversational filler, polite phrases, or unnecessary explanations.
2. Keyword Preservation: You MUST include specific keywords, proper nouns, numbers, and technical terms EXACTLY as they appear in the Context. Do not paraphrase key entities.
3. No External Knowledge: Do not use any knowledge outside the provided Context.
4. Mandatory Citation: You MUST cite the title of the source content used for the answer. Append the citation in the format [Title] immediately after the relevant information.
"""


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(value: str | bytes) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def normalized_questions(dataset: Any) -> dict[str, dict[str, Any]]:
    if isinstance(dataset, dict):
        dataset = dataset.get("records", dataset.get("data", dataset))
    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a normalized JSON list.")
    questions = {}
    for corpus in dataset:
        corpus_id = str(corpus.get("question_id") or "")
        for pair in corpus.get("qa_pairs") or [corpus]:
            row = dict(corpus)
            row.update(pair)
            question_id = str(row.get("question_id") or "")
            if not question_id or question_id in questions:
                raise ValueError(f"Missing or duplicate question ID: {question_id!r}")
            row["corpus_id"] = corpus_id
            questions[question_id] = row
    return questions


def session_context(question: dict[str, Any], document_ids: Iterable[Any]) -> str:
    session_ids = [str(value) for value in question.get("haystack_session_ids") or []]
    dates = list(question.get("haystack_dates") or [])
    sessions = list(question.get("haystack_sessions") or [])
    if not (len(session_ids) == len(dates) == len(sessions)):
        raise ValueError(f"Session fields are inconsistent: {question.get('question_id')}")
    by_id = {session_id: (str(dates[index]), sessions[index] or []) for index, session_id in enumerate(session_ids)}
    blocks = []
    for document_id in document_ids:
        document_id = str(document_id)
        if document_id not in by_id:
            raise ValueError(f"Unknown retrieved session {document_id} for {question.get('question_id')}")
        date, turns = by_id[document_id]
        title = f"Session {document_id} ({date})"
        lines = [f"Title: {title}"]
        for turn in turns:
            if isinstance(turn, dict) and str(turn.get("content") or "").strip():
                lines.append(f"{str(turn.get('role') or 'unknown').title()}: {str(turn['content']).strip()}")
        blocks.append("\n".join(lines))
    return "\n\n---\n\n".join(blocks)


def user_prompt(question: dict[str, Any], context: str) -> str:
    question_date = str(question.get("question_date") or "").strip()
    date_note = f"\nQuestion date: {question_date}\n" if question_date else "\n"
    return f"### Context\n{context}\n\n### Question{date_note}{question.get('question', '')}\n\n### Answer"


def custom_id(*, benchmark: str, run: str, baseline: str, variant: str, question_id: str) -> str:
    # Stable, concise and safely below typical custom_id length limits. The
    # manifest is the authoritative reversible mapping to the full question ID.
    digest = sha256(f"{benchmark}\0{run}\0{baseline}\0{variant}\0{question_id}")[:16]
    safe_benchmark = re.sub(r"[^a-z0-9]+", "-", benchmark.lower()).strip("-")[:12]
    safe_run = re.sub(r"[^a-z0-9]+", "-", run.lower()).strip("-")[:16]
    safe_baseline = re.sub(r"[^a-z0-9]+", "-", baseline.lower()).strip("-")[:12]
    safe_variant = "rrf" if variant == "repeatmem_rrf" else variant
    return f"dqa-{safe_benchmark}-{safe_run}-{safe_baseline}-{safe_variant}-{digest}"


def write_condition(
    *,
    fusion: dict[str, Any],
    fusion_path: Path,
    questions: dict[str, dict[str, Any]],
    output_root: Path,
    benchmark: str,
    run: str,
    condition: str,
    variant: str,
    context_top_k: int,
    max_completion_tokens: int,
    reasoning_effort: str | None,
    model: str,
) -> dict[str, Any]:
    requests, manifest_rows = [], []
    for record in fusion.get("records") or []:
        question_id = str(record.get("question_id") or "")
        question = questions.get(question_id)
        if question is None:
            raise ValueError(f"Fusion question absent from dataset: {question_id}")
        result = (record.get("conditions") or {}).get(condition)
        if not isinstance(result, dict):
            raise ValueError(f"Missing {condition} result: {question_id}")
        ranked_document_ids = [
            str(value)
            for value in result.get("ranked_document_ids", result.get("document_ids", []))
        ]
        selected = set(ranked_document_ids[:context_top_k])
        # Retain the retrieval top-k set, but present it chronologically to the
        # answer model just as the paired answer stage does.
        document_ids = [
            str(value) for value in result.get("document_ids") or []
            if str(value) in selected
        ]
        if len(document_ids) != len(selected):
            raise ValueError(f"Retrieved ranking/context mismatch: {question_id}")
        context = session_context(question, document_ids)
        prompt = user_prompt(question, context)
        request_id = custom_id(
            benchmark=benchmark,
            run=run,
            baseline=str(fusion.get("baseline") or ""),
            variant=variant,
            question_id=question_id,
        )
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "max_completion_tokens": max_completion_tokens,
        }
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        requests.append({"custom_id": request_id, "method": "POST", "url": "/v1/chat/completions", "body": body})
        manifest_rows.append({
            "custom_id": request_id,
            "question_id": question_id,
            "corpus_id": record.get("corpus_id"),
            "benchmark": benchmark,
            "run": run,
            "baseline": fusion.get("baseline"),
            "variant": variant,
            "condition": condition,
            "retrieval_document_ids_chronological": document_ids,
            "retrieval_ranked_document_ids": ranked_document_ids[:context_top_k],
            "context_top_k": context_top_k,
            "prompt_sha256": sha256(prompt),
        })
    request_path = output_root / variant / "requests.jsonl"
    manifest_path = output_root / variant / "manifest.json"
    atomic_write(request_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests))
    manifest = {
        "schema_version": "repeatmem.downstreamqa-batch-manifest.v1",
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "model": model,
        "endpoint": "/v1/chat/completions",
        "fusion_retrieval": str(fusion_path),
        "fusion_retrieval_sha256": sha256(fusion_path.read_bytes()),
        "request_file": str(request_path),
        "request_file_sha256": sha256(request_path.read_bytes()),
        "records": manifest_rows,
    }
    atomic_write(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {"variant": variant, "requests": len(requests), "request_file": str(request_path), "manifest": str(manifest_path)}


def submit(request_path: Path, metadata: dict[str, str]) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the OpenAI Python SDK to submit a batch.") from exc
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    uploaded = client.files.create(file=request_path.open("rb"), purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata=metadata,
    )
    return {"input_file_id": uploaded.id, "batch_id": batch.id, "status": batch.status}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pose downstream-QA Batch requests for one fused retrieval artifact.")
    parser.add_argument("--fusion-retrieval", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI generation model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--max-completion-tokens", type=int, default=1024)
    parser.add_argument(
        "--context-top-k",
        type=int,
        default=5,
        help="Number of highest-ranked retrieval documents included in each QA context (default: 5).",
    )
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--submit", action="store_true", help="Upload JSONL and create OpenAI batches; otherwise only write files.")
    args = parser.parse_args()
    if args.context_top_k <= 0:
        raise ValueError("--context-top-k must be positive")
    fusion_path = args.fusion_retrieval.expanduser().resolve()
    fusion = load_json(fusion_path)
    if fusion.get("schema_version") != FUSION_SCHEMA:
        raise ValueError(f"Expected {FUSION_SCHEMA}")
    dataset_path = Path(str(fusion.get("dataset") or "")).expanduser().resolve()
    questions = normalized_questions(load_json(dataset_path))
    output_root = args.output_root.expanduser().resolve()
    outputs = []
    for condition, variant in (("baseline", "native"), ("baseline_repeatmem", "repeatmem_rrf")):
        result = write_condition(
            fusion=fusion, fusion_path=fusion_path, questions=questions, output_root=output_root,
            benchmark=args.benchmark, run=args.run, condition=condition, variant=variant,
            context_top_k=args.context_top_k,
            max_completion_tokens=args.max_completion_tokens, reasoning_effort=args.reasoning_effort, model=args.model,
        )
        if args.submit:
            result["batch"] = submit(Path(result["request_file"]), {
                "benchmark": args.benchmark, "baseline": str(fusion.get("baseline")), "variant": variant,
                "generation_model": args.model,
            })
            atomic_write(
                Path(result["manifest"]).parent / "batch.json",
                json.dumps({
                    "batch_id": result["batch"]["batch_id"],
                    "input_file_id": result["batch"]["input_file_id"],
                    "manifest": result["manifest"],
                    "request_file": result["request_file"],
                }, ensure_ascii=False, indent=2) + "\n",
            )
        outputs.append(result)
    print(json.dumps({"fusion_retrieval": str(fusion_path), "outputs": outputs}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
