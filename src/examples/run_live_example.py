#!/usr/bin/env python3
"""Run a live RepeatMem example adapted from one LongMemEval case."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from methods.common import atomic_write_json, load_json, validate_safe_corpus
from methods.memconstruct import BuildConfig, RepeatIndexBuilder, build_index_payload
from methods.meminference import RepeatIndex, compose_retrieval
from experiments.run_longmemeval import OpenAIClient


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "data" / "repeatmem_live_example" / "input.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "artifacts" / "longmemeval_ner_example",
    )
    parser.add_argument(
        "--key-generator-model",
        "--openie-model",
        dest="key_generator_model",
        default="gpt-5-mini",
    )
    parser.add_argument("--selector-model", default="gpt-5-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore NER key caches and make new API calls.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = str(os.environ.get(args.api_key_env) or "").strip()
    if not api_key:
        raise SystemExit(f"Set {args.api_key_env} before running this live example.")
    payload: dict[str, Any] = load_json(args.input)
    safe = payload["safe_corpus"]
    corpora = validate_safe_corpus(safe)
    if len(corpora) != 1:
        raise ValueError("The live example requires exactly one corpus")
    corpus_id, documents = next(iter(corpora.items()))
    output_root = args.output_root.expanduser().resolve()
    client = OpenAIClient(api_key=api_key, base_url=args.base_url, retries=3)
    config = BuildConfig(
        extractor_model=args.key_generator_model,
        extractor_reasoning_effort="minimal",
        workers=args.workers,
    )
    builder = RepeatIndexBuilder(
        client,
        config,
        artifact_root=output_root / "index-build",
        force=args.force,
    )
    rows, build_report = builder.build_corpus(corpus_id, documents)
    index_payload = build_index_payload(
        safe_corpus=safe,
        rows_by_corpus={corpus_id: rows},
        config=config,
    )
    index_path = output_root / "repeatmem-index.json"
    atomic_write_json(index_path, index_payload)
    index = RepeatIndex(index_payload)
    selected_ids, selection_trace = index.select(
        corpus_id=corpus_id,
        query=str(payload["query"]),
        client=client,
        model=args.selector_model,
        reasoning_effort="minimal",
        max_completion_tokens=512,
    )
    document_ids = [str(row["document_id"]) for row in documents]
    final_ids, merge_trace = compose_retrieval(
        rows=index.rows(corpus_id),
        selected_entity_ids=selected_ids,
        opaque_to_original={value: value for value in document_ids},
        document_order={value: index for index, value in enumerate(document_ids)},
        baseline_ranked_ids=payload["baseline_ranked_document_ids"],
        top_k=int(payload["top_k"]),
        selected_opaque_document_ids=selection_trace[
            "selected_opaque_document_ids"
        ],
        selection_expression=selection_trace["selection_expression"],
        repeatmem_ranking=selection_trace["repeatmem_ranking"],
    )
    by_id = {str(row["document_id"]): row for row in documents}
    result = {
        "input": str(args.input.resolve()),
        "source": payload.get("source"),
        "key_generator_model": args.key_generator_model,
        "selector_model": args.selector_model,
        "build_report": build_report,
        "index_rows": index.rows(corpus_id),
        "query": payload["query"],
        "selected_entity_ids": selected_ids,
        "selection_expression": selection_trace["selection_expression"],
        "selection_trace": selection_trace,
        "baseline_ranked_document_ids": payload["baseline_ranked_document_ids"],
        "baseline_provenance": payload.get("baseline_provenance"),
        "final_document_ids": final_ids,
        "retrieved_documents": [by_id[value] for value in final_ids],
        "merge_trace": merge_trace,
    }
    result_path = output_root / "result.json"
    atomic_write_json(result_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nSaved live result to {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
