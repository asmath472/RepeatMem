#!/usr/bin/env python3

"""Run staged memory-benchmark comparisons for A-Mem, Mem0, LightMem, and RepeatMem.

Prepare a construction-safe corpus, build its entity index, run or import native
baseline retrieval, augment retrieval, generate paired answers, and evaluate.
Both answer conditions use raw sessions under the same document budget.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import statistics
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing.connection import wait as wait_for_connections
from pathlib import Path
from typing import Any, Sequence

from tqdm.auto import tqdm

from .benchmark_data import (
    flatten_questions,
    format_question_query,
    memorydata_runtime,
)
from .mem0_compat import install_mem0_response_compatibility
from .lightmem_compat import (
    install_client_completion_compatibility,
    install_native_completion_compatibility,
    install_lightmem_openai_compatibility,
)
from methods.common import (
    atomic_write_json,
    canonical_longmemeval_sessions,
    dedupe,
    file_hash,
    load_json,
    prepare_longmemeval,
    render_session,
    stable_hash,
    validate_mapping,
    validate_safe_corpus,
)
from methods.memconstruct import (
    BuildConfig,
    RepeatIndexBuilder,
    build_index_payload,
    convert_legacy_index,
)
from methods.meminference import (
    SELECTION_LANGUAGE,
    RepeatIndex,
    compose_retrieval,
    validate_selected_entity_ids,
)


DEFAULT_DATASET = Path(
    "/mnt/disk1/shan/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json"
)
DEFAULT_MEMORYDATA = Path("/mnt/disk1/shan/AgentMemory/MemoryData")
DEFAULT_PYTHON = Path("/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python")
BASELINES = ("a_mem", "mem0", "lightmem")
BASELINE_AGENT_MARKERS = {"a_mem": "a_mem", "mem0": "mem0", "lightmem": "lightmem"}
_BASELINE_INFERENCE_WORKER_STATE: dict[str, Any] = {}
FULL_SCAN_SYSTEM = """You are a high-recall memory retrieval judge. Examine the one memory
session supplied by the user against the question. Score how useful this session is for
answering the question, including multi-hop evidence and date constraints. Do not assume
other sessions exist. Return JSON only: {\"relevance_score\": 0|1|2|3|4,
\"is_relevant\": true|false, \"rationale\": \"brief evidence-based reason\"}.
Score 4 for direct answer evidence, 3 for strong necessary supporting evidence, 2 for
plausibly useful evidence, 1 for weak topical overlap, and 0 for no useful evidence."""
ANSWER_SYSTEM = """You answer questions using only the retrieved conversation sessions.
Integrate evidence across sessions, preserve entity identity and conditions, compare dates when
needed, and deduplicate repeated facts. If the retrieved sessions are insufficient, say so
briefly. Answer as concisely as possible."""


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def extract_json_object(text: str) -> dict[str, Any]:
    content = str(text or "").strip()
    candidates = [content]
    candidates.extend(
        match.strip()
        for match in re.findall(
            r"```(?:json)?\s*([\s\S]*?)```", content, flags=re.IGNORECASE
        )
    )
    first, last = content.find("{"), content.rfind("}")
    if 0 <= first < last:
        candidates.append(content[first : last + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Model returned invalid or empty JSON")


class OpenAIClient:
    """Small OpenAI-compatible client with complete request/response traces."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        retries: int = 3,
        provider: str = "openai",
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The openai package is required; use the MemoryData Python environment."
            ) from exc
        if provider not in {"openai", "vllm"}:
            raise ValueError(f"Unsupported LLM provider: {provider}")
        if provider == "vllm" and not base_url:
            raise ValueError("--base-url is required when --llm-provider vllm")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.provider = provider
        self.base_url = base_url
        self.retries = max(0, retries)

    @staticmethod
    def _message_text(response: Any) -> str:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return ""
        content = getattr(choices[0].message, "content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "\n".join(
                str(
                    item.get("text")
                    if isinstance(item, dict)
                    else getattr(item, "text", "")
                )
                for item in content
                if (
                    item.get("text")
                    if isinstance(item, dict)
                    else getattr(item, "text", "")
                )
            ).strip()
        return str(content or "").strip()

    @staticmethod
    def _usage(response: Any) -> dict[str, Any]:
        usage = getattr(response, "usage", None)
        details = getattr(usage, "completion_tokens_details", None)
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        }

    def chat(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, str]],
        max_completion_tokens: int,
        reasoning_effort: str | None,
        json_mode: bool,
    ) -> tuple[str, dict[str, Any]]:
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        # vLLM's OpenAI-compatible API does not universally accept OpenAI's
        # reasoning_effort parameter. The served model's chat template controls
        # reasoning behavior instead.
        if reasoning_effort and self.provider == "openai":
            request["reasoning_effort"] = reasoning_effort
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        last_error: Exception | None = None
        prior_errors: list[str] = []
        current_max_completion_tokens = max_completion_tokens
        retry_cap = max(max_completion_tokens, 32768)
        for attempt in range(self.retries + 1):
            token_limit_field = (
                "max_tokens" if self.provider == "vllm" else "max_completion_tokens"
            )
            attempt_request = {
                **request,
                token_limit_field: current_max_completion_tokens,
            }
            started = time.time()
            try:
                response = self.client.chat.completions.create(**attempt_request)
                text = self._message_text(response)
                choices = getattr(response, "choices", None) or []
                choice = choices[0] if choices else None
                message = getattr(choice, "message", None)
                finish_reason = getattr(choice, "finish_reason", None)
                refusal = getattr(message, "refusal", None)
                trace = {
                    "stage": stage,
                    "model": model,
                    "llm_provider": self.provider,
                    "base_url": self.base_url,
                    "messages": messages,
                    "request_sha256": stable_hash(attempt_request),
                    "requested_max_completion_tokens": max_completion_tokens,
                    "max_completion_tokens": current_max_completion_tokens,
                    "reasoning_effort": reasoning_effort,
                    "json_mode": json_mode,
                    "response": text,
                    "response_id": getattr(response, "id", None),
                    "usage": self._usage(response),
                    "latency_seconds": time.time() - started,
                    "attempt": attempt + 1,
                    "finish_reason": finish_reason,
                    "prior_errors": list(prior_errors),
                }
                if not text:
                    usage = trace["usage"]
                    raise ValueError(
                        "Model returned an empty response "
                        f"(finish_reason={finish_reason!r}, refusal={refusal!r}, "
                        f"completion_tokens={usage.get('completion_tokens')!r}, "
                        f"reasoning_tokens={usage.get('reasoning_tokens')!r}, "
                        f"max_completion_tokens={current_max_completion_tokens})"
                    )
                return text, trace
            except Exception as exc:
                last_error = exc
                prior_errors.append(str(exc))
                if attempt < self.retries:
                    if "Model returned an empty response" in str(exc):
                        current_max_completion_tokens = min(
                            current_max_completion_tokens * 2, retry_cap
                        )
                    time.sleep(min(2**attempt, 8))
        assert last_error is not None
        raise last_error

    def chat_json(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        raw, trace = self.chat(json_mode=True, **kwargs)
        parsed = extract_json_object(raw)
        trace["parsed_response"] = parsed
        return parsed, trace

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str,
        batch_size: int,
    ) -> tuple[list[list[float]], list[dict[str, Any]]]:
        vectors: list[list[float]] = []
        traces: list[dict[str, Any]] = []
        for start in range(0, len(texts), max(1, batch_size)):
            batch = list(texts[start : start + max(1, batch_size)])
            started = time.time()
            response = self.client.embeddings.create(model=model, input=batch)
            vectors.extend([list(item.embedding) for item in response.data])
            traces.append(
                {
                    "stage": "repeatmem_entity_embedding",
                    "model": model,
                    "batch_start": start,
                    "input_sha256": [stable_hash(text) for text in batch],
                    "usage": self._usage(response),
                    "latency_seconds": time.time() - started,
                    "response_id": getattr(response, "id", None),
                }
            )
        if len(vectors) != len(texts):
            raise ValueError("Embedding response count mismatch")
        return vectors, traces


def require_client(args: argparse.Namespace) -> OpenAIClient:
    key = str(os.environ.get(args.api_key_env) or "").strip()
    if not key:
        raise SystemExit(f"{args.api_key_env} is not set")
    return OpenAIClient(
        api_key=key,
        base_url=args.base_url,
        retries=2,
        provider=args.llm_provider,
    )


def load_dataset(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    if not isinstance(payload, list):
        raise ValueError("Benchmark dataset must be a JSON list")
    return payload


def select_entries(
    entries: Sequence[dict[str, Any]],
    *,
    limit: int | None,
    question_ids: str | None,
) -> list[dict[str, Any]]:
    if question_ids:
        requested = dedupe(question_ids.split(","))
        by_id = {str(row.get("question_id")): row for row in entries}
        missing = set(requested) - set(by_id)
        if missing:
            raise ValueError(f"Question IDs missing from dataset: {sorted(missing)}")
        selected = [by_id[value] for value in requested]
    else:
        selected = list(entries)
    return selected[:limit] if limit else selected


def entries_for_mapping(
    *, dataset_path: Path, safe_path: Path, mapping_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    dataset = load_dataset(dataset_path)
    safe = load_json(safe_path)
    mapping = load_json(mapping_path)
    corpus_ids = list(validate_safe_corpus(safe))
    by_id = {str(row.get("question_id")): row for row in dataset}
    missing = set(corpus_ids) - set(by_id)
    if missing:
        raise ValueError(f"Mapped corpora missing from dataset: {sorted(missing)}")
    entries = [by_id[corpus_id] for corpus_id in corpus_ids]
    validate_mapping(
        mapping,
        safe_corpus=safe,
        entries=entries,
        dataset_sha256=file_hash(dataset_path),
    )
    return entries, safe, mapping


def build_question_query(entry: dict[str, Any]) -> str:
    return format_question_query(entry)


def document_maps(
    mapping: dict[str, Any], corpus_id: str
) -> tuple[dict[str, str], dict[str, int]]:
    rows = mapping["corpora"][corpus_id]["documents"]
    opaque_to_original = {
        str(row["document_id"]): str(row["original_session_id"]) for row in rows
    }
    order = {str(row["original_session_id"]): int(row["index"]) for row in rows}
    if len(opaque_to_original) != len(rows) or len(order) != len(rows):
        raise ValueError(f"Non-bijective document mapping: {corpus_id}")
    return opaque_to_original, order


def retrieval_source_document_map(
    mapping: dict[str, Any], corpus_id: str
) -> dict[str, str]:
    rows = mapping["corpora"][corpus_id]["documents"]
    source_to_document: dict[str, str] = {}
    for row in rows:
        document_id = str(row["original_session_id"])
        for source_id in row["retrieval_source_ids"]:
            source_id = str(source_id)
            existing = source_to_document.get(source_id)
            if existing is not None and existing != document_id:
                raise ValueError(
                    f"Ambiguous retrieval source ID: {corpus_id}/{source_id}"
                )
            source_to_document[source_id] = document_id
    return source_to_document


def cmd_prepare(args: argparse.Namespace) -> int:
    dataset_path = args.dataset.expanduser().resolve()
    entries = select_entries(
        load_dataset(dataset_path), limit=args.limit, question_ids=args.question_ids
    )
    safe, mapping = prepare_longmemeval(entries, dataset_sha256=file_hash(dataset_path))
    atomic_write_json(args.safe_corpus, safe)
    atomic_write_json(args.mapping, mapping)
    manifest = {
        "created_at": utc_now(),
        "stage": "prepare_longmemeval",
        "dataset": str(dataset_path),
        "dataset_sha256": file_hash(dataset_path),
        "corpus_count": len(entries),
        "question_count": len(flatten_questions(entries)),
        "session_count": sum(len(rows) for rows in safe["corpora"].values()),
        "safe_corpus": str(args.safe_corpus.resolve()),
        "safe_corpus_sha256": stable_hash(safe),
        "mapping": str(args.mapping.resolve()),
        "construction_contains_query_answer_oracle": False,
    }
    atomic_write_json(args.manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0



def _full_scan_documents(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Render the same user-only sessions used to construct the RepeatMem corpus."""
    corpus_id = str(entry["question_id"])
    sessions, _ = canonical_longmemeval_sessions(entry)
    documents = []
    for index, (turns, document_id, date) in enumerate(sessions):
        user_turns = [
            turn
            for turn in (turns or [])
            if isinstance(turn, dict)
            and str(turn.get("role") or "").casefold() == "user"
        ]
        documents.append(
            {
                "document_id": document_id,
                "date": date,
                "order": index,
                "text": render_session(document_id, date, user_turns),
            }
        )
    if not documents:
        raise ValueError(f"Full-Scan corpus has no sessions: {corpus_id}")
    return documents


def _full_scan_score_document(
    *,
    client: OpenAIClient,
    model: str,
    query: str,
    document: dict[str, Any],
    reasoning_effort: str | None,
    max_completion_tokens: int,
) -> dict[str, Any]:
    result, trace = client.chat_json(
        stage="full_scan_document_relevance",
        model=model,
        messages=[
            {"role": "system", "content": FULL_SCAN_SYSTEM},
            {
                "role": "user",
                "content": f"{query}\n\nMemory session to examine:\n{document['text']}",
            },
        ],
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
    )
    raw_score = result.get("relevance_score", result.get("score", 0))
    try:
        score = float(raw_score)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Full-Scan response has invalid relevance_score: {raw_score!r}"
        ) from exc
    if not math.isfinite(score):
        raise ValueError("Full-Scan relevance_score must be finite")
    score = max(0.0, min(4.0, score))
    # Raw session text is already represented in the benchmark input. Keep the
    # trace auditable without duplicating it once per query in output artifacts.
    trace.pop("messages", None)
    return {
        "document_id": document["document_id"],
        "date": document["date"],
        "order": document["order"],
        "relevance_score": score,
        "is_relevant": bool(result.get("is_relevant", score >= 2.0)),
        "rationale": str(result.get("rationale") or ""),
        "trace": trace,
    }


def _full_scan_checkpoint_matches(
    payload: dict[str, Any], *, fingerprint: str, question_id: str
) -> bool:
    return (
        payload.get("schema_version") == "repeatmem.full-scan-checkpoint.v1"
        and payload.get("fingerprint") == fingerprint
        and payload.get("question_id") == question_id
        and isinstance(payload.get("record"), dict)
    )


def cmd_full_scan(args: argparse.Namespace) -> int:
    """LLM-score every raw memory session at query time, with zero construction."""
    if args.reuse_result and args.force:
        raise ValueError("--reuse-result cannot be combined with --force")
    dataset_path = args.dataset.expanduser().resolve()
    safe_path = args.safe_corpus.expanduser().resolve()
    mapping_path = args.mapping.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "retrieval.json"
    entries, safe, mapping = entries_for_mapping(
        dataset_path=dataset_path, safe_path=safe_path, mapping_path=mapping_path
    )
    questions = flatten_questions(entries)
    fingerprint = stable_hash(
        {
            "method": "full_scan_llm_user_only_v2",
            "dataset_sha256": file_hash(dataset_path),
            "safe_corpus_sha256": stable_hash(safe),
            "mapping_sha256": file_hash(mapping_path),
            "model": args.model,
            "llm_provider": args.llm_provider,
            "base_url": args.base_url,
            "top_k": args.top_k,
            "reasoning_effort": args.reasoning_effort,
            "max_completion_tokens": args.max_completion_tokens,
        }
    )
    if args.reuse_result and output_path.is_file():
        existing = load_json(output_path)
        if (
            existing.get("schema_version") == "repeatmem.baseline-retrieval.v1"
            and existing.get("baseline") == "full_scan"
            and existing.get("full_scan_fingerprint") == fingerprint
        ):
            print(f"[full-scan cache] hit {output_path}", flush=True)
            return 0

    # Validate credentials before spending work. The per-thread clients below
    # avoid sharing a transport across concurrent document scans.
    require_client(args)
    key = str(os.environ[args.api_key_env])
    checkpoint_root = output_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    records_by_question: dict[str, dict[str, Any]] = {}
    for question in questions:
        question_id = str(question["question_id"])
        checkpoint_path = checkpoint_root / f"{question_id}.json"
        if not args.force and checkpoint_path.is_file():
            try:
                checkpoint = load_json(checkpoint_path)
            except (OSError, json.JSONDecodeError, ValueError):
                checkpoint = {}
            if _full_scan_checkpoint_matches(
                checkpoint, fingerprint=fingerprint, question_id=question_id
            ):
                records_by_question[question_id] = checkpoint["record"]

    pending = [question for question in questions if str(question["question_id"]) not in records_by_question]
    print(
        f"[full-scan] queries={len(questions)} cached={len(records_by_question)} "
        f"pending={len(pending)} document-workers={args.workers}",
        flush=True,
    )
    started = time.monotonic()
    for query_index, question in enumerate(pending, 1):
        question_id = str(question["question_id"])
        corpus_id = str(question["corpus_id"])
        entry = next(entry for entry in entries if str(entry["question_id"]) == corpus_id)
        documents = _full_scan_documents(entry)
        query = build_question_query(question)
        thread_local = threading.local()

        def score(document: dict[str, Any]) -> dict[str, Any]:
            client = getattr(thread_local, "client", None)
            if client is None:
                client = OpenAIClient(
                    api_key=key,
                    base_url=args.base_url,
                    retries=2,
                    provider=args.llm_provider,
                )
                thread_local.client = client
            return _full_scan_score_document(
                client=client,
                model=args.model,
                query=query,
                document=document,
                reasoning_effort=args.reasoning_effort,
                max_completion_tokens=args.max_completion_tokens,
            )

        scan_started = time.monotonic()
        scores = []
        with ThreadPoolExecutor(max_workers=min(args.workers, len(documents))) as executor:
            futures = {executor.submit(score, document): document for document in documents}
            progress = tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Full-Scan {question_id}",
                unit="session",
                dynamic_ncols=True,
                file=sys.stderr,
            )
            for future in progress:
                scores.append(future.result())
        scores.sort(key=lambda item: (-item["relevance_score"], item["order"], item["document_id"]))
        ranked = [item["document_id"] for item in scores[: args.top_k]]
        _, document_order = document_maps(mapping, corpus_id)
        if set(ranked) - set(document_order):
            raise ValueError(f"Full-Scan returned IDs outside mapping: {question_id}")
        chronological = sorted(ranked, key=document_order.__getitem__)
        record = {
            "question_id": question_id,
            "corpus_id": corpus_id,
            "baseline": "full_scan",
            "query": query,
            "native_retrieval_k": args.top_k,
            "native_retrieved_memories": [],
            "native_ranked_source_id_groups": [[document_id] for document_id in ranked],
            "mapped_ranked_document_id_groups": [[document_id] for document_id in ranked],
            "baseline_ranked_document_ids": ranked,
            "baseline_final_chronological_document_ids": chronological,
            "mapping_validation": {
                "known_document_count": len(document_order),
                "all_retrieved_ids_known": True,
                "final_document_budget": args.top_k,
                "within_budget": len(chronological) <= args.top_k,
            },
            "full_scan": {
                "construction_duration_seconds": 0.0,
                "documents_examined": len(documents),
                "llm_calls": len(scores),
                "query_duration_seconds": time.monotonic() - scan_started,
                "candidate_scores": scores,
            },
        }
        checkpoint_path = checkpoint_root / f"{question_id}.json"
        atomic_write_json(
            checkpoint_path,
            {
                "schema_version": "repeatmem.full-scan-checkpoint.v1",
                "fingerprint": fingerprint,
                "question_id": question_id,
                "record": record,
            },
        )
        records_by_question[question_id] = record
        print(
            f"[full-scan {query_index}/{len(pending)}] {question_id}: "
            f"examined={len(documents)} seconds={record['full_scan']['query_duration_seconds']:.1f}",
            flush=True,
        )

    records = [records_by_question[str(question["question_id"])] for question in questions]
    elapsed = time.monotonic() - started
    payload = {
        "schema_version": "repeatmem.baseline-retrieval.v1",
        "created_at": utc_now(),
        "baseline": "full_scan",
        "dataset": str(dataset_path),
        "dataset_sha256": file_hash(dataset_path),
        "safe_corpus_sha256": stable_hash(safe),
        "mapping_sha256": file_hash(mapping_path),
        "top_k": args.top_k,
        "full_scan_fingerprint": fingerprint,
        "full_scan_configuration": {
            "method": "one_llm_relevance_judgment_per_user_only_memory_session",
            "model": args.model,
            "llm_provider": args.llm_provider,
            "base_url": args.base_url,
            "reasoning_effort": args.reasoning_effort,
            "max_completion_tokens": args.max_completion_tokens,
            "construction_duration_seconds": 0.0,
            "document_workers": args.workers,
            "query_duration_seconds_excluding_cached": elapsed,
        },
        "records": records,
    }
    atomic_write_json(output_root / "construction_manifest.json", {
        "schema_version": "repeatmem.full-scan-construction.v1",
        "created_at": utc_now(),
        "construction_duration_seconds": 0.0,
        "llm_calls": 0,
        "index_created": False,
    })
    atomic_write_json(output_path, payload)
    print(json.dumps({"output": str(output_path), "queries": len(records), "seconds": elapsed}, indent=2))
    return 0


def build_config(args: argparse.Namespace) -> BuildConfig:
    return BuildConfig(
        extractor_model=args.extractor_model,
        extractor_reasoning_effort=args.extractor_reasoning_effort,
        max_session_chars=args.max_session_chars,
        ner_max_completion_tokens=args.ner_max_completion_tokens,
        minimum_distinct_documents=args.minimum_distinct_documents,
        workers=args.workers,
    )


def cmd_build(args: argparse.Namespace) -> int:
    construction_started_at = utc_now()
    construction_started = time.monotonic()
    safe = load_json(args.safe_corpus)
    corpora = validate_safe_corpus(safe)
    client = require_client(args)
    config = build_config(args)
    builder = RepeatIndexBuilder(
        client, config, artifact_root=args.artifact_root, force=args.force
    )
    rows_by_corpus: dict[str, list[dict[str, Any]]] = {}
    reports = []
    for corpus_id, documents in corpora.items():
        rows, report = builder.build_corpus(corpus_id, documents)
        rows_by_corpus[corpus_id] = rows
        reports.append(report)
        skipped = report.get("skipped_context_count", 0)
        skipped_text = f", {skipped} skipped contexts" if skipped else ""
        print(
            f"[constructed] {corpus_id}: "
            f"{report['named_entity_mention_count']} NER key mentions, "
            f"{report['normalized_entity_count']} normalized keys -> "
            f"{report['entity_row_count']} key rows{skipped_text}",
            flush=True,
        )
    payload = build_index_payload(
        safe_corpus=safe, rows_by_corpus=rows_by_corpus, config=config
    )
    atomic_write_json(args.output_index, payload)
    construction_duration_seconds = time.monotonic() - construction_started
    construction_completed_at = utc_now()
    manifest = {
        "created_at": construction_completed_at,
        "construction_started_at": construction_started_at,
        "construction_completed_at": construction_completed_at,
        "construction_duration_seconds": construction_duration_seconds,
        "stage": "build_repeatmem_index",
        "safe_corpus": str(args.safe_corpus.resolve()),
        "safe_corpus_sha256": stable_hash(safe),
        "output_index": str(args.output_index.resolve()),
        "index_sha256": file_hash(args.output_index),
        "construction_contains_query_answer_oracle": False,
        "reports": reports,
    }
    atomic_write_json(args.artifact_root / "construction_manifest.json", manifest)
    print(
        f"[timing] RepeatMem construction: "
        f"{construction_duration_seconds:.3f} seconds",
        flush=True,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def cmd_import_legacy_index(args: argparse.Namespace) -> int:
    safe = load_json(args.safe_corpus)
    payload = convert_legacy_index(
        load_json(args.legacy_index),
        safe,
        legacy_opaque=load_json(args.legacy_opaque_corpus),
    )
    atomic_write_json(args.output_index, payload)
    report = {
        "created_at": utc_now(),
        "stage": "import_memorydata_repeatmem_index",
        "legacy_index": str(args.legacy_index.resolve()),
        "legacy_index_sha256": file_hash(args.legacy_index),
        "legacy_opaque_corpus": str(args.legacy_opaque_corpus.resolve()),
        "legacy_opaque_corpus_sha256": file_hash(args.legacy_opaque_corpus),
        "output_index": str(args.output_index.resolve()),
        "index_sha256": file_hash(args.output_index),
        "safe_corpus_sha256": stable_hash(safe),
    }
    atomic_write_json(args.output_index.with_suffix(".manifest.json"), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _result_question_id(row: dict[str, Any]) -> str:
    metadata = row.get("eval_metadata") or {}
    telemetry = row.get("lifelong_telemetry_event") or {}
    telemetry_metadata = telemetry.get("eval_metadata") or {}
    return str(
        metadata.get("question_id")
        or telemetry_metadata.get("question_id")
        or row.get("qa_pair_id")
        or row.get("question_id")
        or ""
    )


def standardize_baseline_results(
    *,
    baseline: str,
    source_path: Path,
    dataset_path: Path,
    safe_path: Path,
    mapping_path: Path,
    top_k: int,
    allow_query_policy_mismatch: bool = False,
) -> dict[str, Any]:
    if baseline not in BASELINES:
        raise ValueError(f"Unsupported baseline: {baseline}")
    entries, safe, mapping = entries_for_mapping(
        dataset_path=dataset_path, safe_path=safe_path, mapping_path=mapping_path
    )
    source = load_json(source_path)
    agent_config = source.get("agent_config") or {}
    agent_name = str(agent_config.get("agent_name") or "").casefold()
    if BASELINE_AGENT_MARKERS[baseline] not in agent_name:
        raise ValueError(
            f"Result agent {agent_config.get('agent_name')!r} is not {baseline}"
        )
    native_k = int(agent_config.get("retrieve_num") or 0)
    if native_k < top_k:
        raise ValueError(f"Native result k={native_k} is below requested k={top_k}")
    source_dataset_config = source.get("dataset_config") or {}
    source_dataset_value = str(source_dataset_config.get("test_files") or "").strip()
    source_dataset_path = Path(source_dataset_value).expanduser().resolve()
    if not source_dataset_value or not source_dataset_path.is_file():
        raise ValueError("Native baseline source dataset is unavailable")
    source_dataset = {
        str(row.get("question_id")): row for row in load_dataset(source_dataset_path)
    }
    questions = flatten_questions(entries)
    for entry in entries:
        corpus_id = str(entry["question_id"])
        source_entry = source_dataset.get(corpus_id)
        if source_entry is None:
            raise ValueError(f"Native source dataset missing corpus: {corpus_id}")
        comparison_fields = (
            "benchmark",
            "qa_pairs",
            "question",
            "question_date",
            "haystack_session_ids",
            "haystack_dates",
            "haystack_sessions",
        )
        expected = {field: entry.get(field) for field in comparison_fields}
        observed = {field: source_entry.get(field) for field in comparison_fields}
        if stable_hash(observed) != stable_hash(expected):
            raise ValueError(f"Native baseline source corpus mismatch: {corpus_id}")
    qdate_enabled = bool(source_dataset_config.get("include_question_date_in_query"))
    if (
        any(str(question.get("question_date") or "").strip() for question in questions)
        and not qdate_enabled
        and not allow_query_policy_mismatch
    ):
        raise ValueError(
            "Native baseline did not include question_date; pass "
            "--allow-query-policy-mismatch only for diagnostic artifact replay"
        )
    source_rows: dict[str, dict[str, Any]] = {}
    for row in source.get("data") or []:
        question_id = _result_question_id(row)
        if question_id:
            if question_id in source_rows:
                raise ValueError(f"Duplicate baseline result: {question_id}")
            source_rows[question_id] = row
    records = []
    for question in questions:
        question_id = str(question["question_id"])
        corpus_id = str(question["corpus_id"])
        if question_id not in source_rows:
            raise ValueError(f"Baseline result missing question: {question_id}")
        row = source_rows[question_id]
        groups = row.get("retrieved_source_id_groups")
        if not isinstance(groups, list):
            raise ValueError(f"Missing provenance groups: {baseline}/{corpus_id}")
        _, document_order = document_maps(mapping, corpus_id)
        source_to_document = retrieval_source_document_map(mapping, corpus_id)
        known_sources = set(source_to_document)
        native_source_groups: list[list[str]] = []
        mapped_document_groups: list[list[str]] = []
        for rank, group in enumerate(groups[:top_k]):
            if not isinstance(group, list):
                raise ValueError(f"Invalid provenance group: {corpus_id}/rank{rank}")
            normalized = dedupe(group)
            if not normalized:
                raise ValueError(f"Empty provenance group: {corpus_id}/rank{rank}")
            unknown = set(normalized) - known_sources
            if unknown:
                raise ValueError(
                    f"Baseline IDs are not source documents: {corpus_id}/{sorted(unknown)}"
                )
            native_source_groups.append(normalized)
            mapped_document_groups.append(
                dedupe(source_to_document[source_id] for source_id in normalized)
            )
        ranked = dedupe(
            document_id for group in mapped_document_groups for document_id in group
        )[:top_k]
        chronological = sorted(ranked, key=document_order.__getitem__)
        raw_memories = row.get("retrieved_memories") or []
        if not isinstance(raw_memories, list):
            raise ValueError(f"retrieved_memories must be a list: {corpus_id}")
        records.append(
            {
                "question_id": question_id,
                "corpus_id": corpus_id,
                "baseline": baseline,
                "query": build_question_query(question),
                "native_retrieval_k": native_k,
                "native_retrieved_memories": raw_memories,
                "retrieval_search_seconds": (
                    float(row["retrieval_search_seconds"])
                    if isinstance(row.get("retrieval_search_seconds"), (int, float))
                    else None
                ),
                "native_ranked_source_id_groups": native_source_groups,
                "mapped_ranked_document_id_groups": mapped_document_groups,
                "baseline_ranked_document_ids": ranked,
                "baseline_final_chronological_document_ids": chronological,
                "mapping_validation": {
                    "known_document_count": len(document_order),
                    "known_retrieval_source_count": len(known_sources),
                    "all_retrieved_ids_known": True,
                    "flattened_duplicate_count": (
                        sum(len(group) for group in mapped_document_groups) - len(ranked)
                    ),
                    "final_document_budget": top_k,
                    "within_budget": len(chronological) <= top_k,
                },
            }
        )
    return {
        "schema_version": "repeatmem.baseline-retrieval.v1",
        "created_at": utc_now(),
        "baseline": baseline,
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": file_hash(dataset_path),
        "safe_corpus_sha256": stable_hash(safe),
        "mapping_sha256": file_hash(mapping_path),
        "source_memorydata_result": str(source_path.resolve()),
        "source_memorydata_result_sha256": file_hash(source_path),
        "source_memorydata_dataset": str(source_dataset_path),
        "source_memorydata_dataset_sha256": file_hash(source_dataset_path),
        "source_question_date_in_query": qdate_enabled,
        "top_k": top_k,
        "records": records,
    }


def validate_cached_baseline_retrieval(
    *,
    path: Path,
    baseline: str,
    dataset_path: Path,
    safe_path: Path,
    mapping_path: Path,
    top_k: int,
) -> dict[str, Any]:
    """Validate a standardized baseline artifact before reusing it."""
    entries, safe, mapping = entries_for_mapping(
        dataset_path=dataset_path,
        safe_path=safe_path,
        mapping_path=mapping_path,
    )
    payload = load_json(path)
    expected_metadata = {
        "schema_version": "repeatmem.baseline-retrieval.v1",
        "baseline": baseline,
        "dataset_sha256": file_hash(dataset_path),
        "safe_corpus_sha256": stable_hash(safe),
        "mapping_sha256": file_hash(mapping_path),
        "top_k": top_k,
    }
    for key, expected in expected_metadata.items():
        if payload.get(key) != expected:
            raise ValueError(
                f"Cached baseline {key} mismatch: "
                f"expected {expected!r}, got {payload.get(key)!r}"
            )

    questions = flatten_questions(entries)
    expected_questions = {
        str(question["question_id"]): question for question in questions
    }
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Cached baseline records must be a list")
    cached_records: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Cached baseline record must be an object")
        question_id = str(record.get("question_id") or record.get("corpus_id") or "")
        if not question_id or question_id in cached_records:
            raise ValueError(f"Missing or duplicate cached question ID: {question_id!r}")
        cached_records[question_id] = record
    if set(cached_records) != set(expected_questions):
        raise ValueError("Cached baseline question IDs differ from prepared dataset")

    for question_id, question in expected_questions.items():
        record = cached_records[question_id]
        corpus_id = str(question["corpus_id"])
        if (
            str(record.get("corpus_id") or "") != corpus_id
            or record.get("baseline") != baseline
            or record.get("query") != build_question_query(question)
        ):
            raise ValueError(f"Cached baseline record mismatch: {question_id}")
        ranked = record.get("baseline_ranked_document_ids")
        if (
            not isinstance(ranked, list)
            or any(not isinstance(value, str) for value in ranked)
            or len(ranked) != len(set(ranked))
            or len(ranked) > top_k
        ):
            raise ValueError(f"Invalid cached baseline ranking: {question_id}")
        _, document_order = document_maps(mapping, corpus_id)
        unknown = set(ranked) - set(document_order)
        if unknown:
            raise ValueError(
                f"Cached baseline contains unknown documents: "
                f"{question_id}/{sorted(unknown)}"
            )
    return payload


def cmd_import_baseline(args: argparse.Namespace) -> int:
    payload = standardize_baseline_results(
        baseline=args.baseline,
        source_path=args.memorydata_results.expanduser().resolve(),
        dataset_path=args.dataset.expanduser().resolve(),
        safe_path=args.safe_corpus.expanduser().resolve(),
        mapping_path=args.mapping.expanduser().resolve(),
        top_k=args.top_k,
        allow_query_policy_mismatch=args.allow_query_policy_mismatch,
    )
    atomic_write_json(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "baseline": args.baseline,
                "record_count": len(payload["records"]),
                "source_sha256": payload["source_memorydata_result_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required for native baseline execution; use the MemoryData Python."
        ) from exc
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be an object: {path}")
    return payload


def _resolve_manifest_path(value: str, manifest_path: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_path.parent / path
    return path.resolve()


def _expose_memorydata_methods(memorydata_root: Path) -> None:
    """Let the loaded RepeatMem methods package find MemoryData adapters."""
    native_methods_root = (memorydata_root / "methods").resolve()
    if not native_methods_root.is_dir():
        raise ValueError(
            f"MemoryData methods directory not found: {native_methods_root}"
        )

    methods_package = sys.modules.get("methods")
    package_paths = getattr(methods_package, "__path__", None)
    if methods_package is None or package_paths is None:
        raise RuntimeError("RepeatMem methods package is not loaded")

    native_path = str(native_methods_root)
    combined_paths = list(package_paths)
    if native_path not in combined_paths:
        combined_paths.append(native_path)
        methods_package.__path__ = combined_paths
        package_spec = getattr(methods_package, "__spec__", None)
        if package_spec is not None:
            package_spec.submodule_search_locations = combined_paths


def _indexed_baseline_configuration(
    *,
    manifest_path: Path,
    baseline: str,
    dataset_path: Path,
    required_question_ids: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    """Load canonical configs and verify every selected native index is ready."""
    manifest_path = manifest_path.expanduser().resolve()
    manifest = load_json(manifest_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported baseline index manifest schema")
    manifest_dataset = manifest.get("dataset") or {}
    if manifest_dataset.get("sha256") != file_hash(dataset_path):
        raise ValueError("Baseline index manifest belongs to a different dataset")

    baseline_item = (manifest.get("baselines") or {}).get(baseline)
    if not isinstance(baseline_item, dict):
        raise ValueError(f"Baseline index manifest has no {baseline} entry")
    index_root = _resolve_manifest_path(str(baseline_item["index_root"]), manifest_path)
    entries = {
        str(entry.get("question_id")): entry
        for entry in baseline_item.get("entries") or []
    }
    unavailable = []
    for question_id in required_question_ids:
        entry = entries.get(str(question_id))
        if entry is None or entry.get("status") != "ready":
            unavailable.append(str(question_id))
            continue
        index_dir = index_root / str(entry.get("index_dir") or "")
        if not index_dir.is_dir():
            unavailable.append(str(question_id))
    if unavailable:
        preview = ", ".join(unavailable[:10])
        suffix = "..." if len(unavailable) > 10 else ""
        raise ValueError(
            f"{baseline} has {len(unavailable)} selected native indexes unavailable: "
            f"{preview}{suffix}. Run build_baseline_indexes.sh first."
        )

    result_summary = baseline_item.get("result") or {}
    result_value = str(result_summary.get("path") or "").strip()
    if not result_value:
        raise ValueError(f"Baseline manifest has no canonical result config for {baseline}")
    result_path = _resolve_manifest_path(result_value, manifest_path)
    source_result = load_json(result_path)
    agent = dict(source_result.get("agent_config") or {})
    dataset_config = dict(source_result.get("dataset_config") or {})
    marker = BASELINE_AGENT_MARKERS[baseline]
    if marker not in str(agent.get("agent_name") or "").casefold():
        raise ValueError(f"Manifest result config does not match {baseline}")

    source_dataset_value = str(dataset_config.get("test_files") or "").strip()
    source_dataset_path = Path(source_dataset_value).expanduser().resolve()
    if not source_dataset_path.is_file() or file_hash(source_dataset_path) != file_hash(dataset_path):
        raise ValueError("Manifest result config uses a different source dataset")

    if index_root.parent.name != "agents":
        raise ValueError(f"Cannot derive artifact root from native index path: {index_root}")
    artifact_root = index_root.parent.parent
    expected_name = (
        f"{agent['agent_name']}_{dataset_config['sub_dataset']}"
        f"_chunk{agent.get('agent_chunk_size', dataset_config.get('chunk_size'))}"
        f"_model{agent['model']}"
    )
    if index_root.name != expected_name:
        raise ValueError(
            f"Canonical config resolves to {expected_name}, not {index_root.name}"
        )
    return agent, dataset_config, artifact_root, index_root


def _unpack_native_query_data(query_data: Sequence[Any]) -> tuple[Any, Any, Any, Any]:
    if len(query_data) == 4:
        return tuple(query_data)  # type: ignore[return-value]
    if len(query_data) == 3:
        return (*query_data, None)
    raise ValueError(f"Unexpected native query tuple length: {len(query_data)}")


def _native_query_question_id(
    qa_pair_id: Any, eval_metadata: Any
) -> str:
    metadata = eval_metadata if isinstance(eval_metadata, dict) else {}
    return str(metadata.get("question_id") or qa_pair_id or "")


def _baseline_inference_process_entry(
    send_connection: Any, context_index: int
) -> None:
    """Run one context in a fresh process and persist its checkpoint."""
    try:
        state = _BASELINE_INFERENCE_WORKER_STATE
        if not state:
            raise RuntimeError("Baseline inference worker state was not initialized")

        memorydata_root = Path(state["memorydata_root"])
        os.chdir(memorydata_root)
        _expose_memorydata_methods(memorydata_root)
        install_native_completion_compatibility()
        if state["baseline"] == "lightmem":
            install_lightmem_openai_compatibility(memorydata_root)
        if state["baseline"] == "a_mem" and state.get(
            "install_a_mem_embedding_compatibility", True
        ):
            from .build_baseline_indexes import (
                _install_a_mem_embedding_compatibility,
            )

            _install_a_mem_embedding_compatibility(memorydata_root)

        save_folder = Path(
            state["generate_agent_save_folder"](
                state["agent_config"],
                state["dataset_config"],
                context_index,
            )
        ).resolve()
        if state["baseline"] == "mem0":
            # Mem0 reads this at module import time. A fresh process and
            # context-local value prevent workers from sharing runtime state.
            os.environ["MEM0_DIR"] = str(save_folder / "mem0_home")
            install_mem0_response_compatibility(memorydata_root)

        started = time.monotonic()
        agent, _ = state["initialize_and_memorize_agent"](
            state["agent_config"],
            state["dataset_config"],
            str(save_folder),
            state["context_chunks"][context_index],
            context_index,
            state["total_contexts"],
            load_existing_only=state.get("load_existing_only", True),
            force_rebuild=(
                state.get("force_rebuild", False)
                or (
                    state["baseline"] == "mem0"
                    and not state.get("load_existing_only", True)
                )
            ),
        )
        if state["baseline"] == "lightmem":
            # Native retrieval also generates an answer through MemoryData's
            # outer agent client, separate from LightMem's extraction manager.
            install_client_completion_compatibility(agent.client)
        if os.environ.get("RETRIEVAL_ONLY") == "1":
            # Memorization is complete. Skip only the native answer call and
            # retain each handler's retrieval, timing, and provenance output.
            if state["baseline"] == "a_mem":
                agent.a_mem.ask_with_retrieved_context = lambda *args, **kwargs: ""
            elif state["baseline"] == "mem0":
                from types import SimpleNamespace

                agent.client.chat.completions.create = lambda *args, **kwargs: (
                    SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=""))],
                        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
                    )
                )
            elif state["baseline"] == "lightmem":
                agent._generate_answer_from_memories = (
                    lambda *args, **kwargs: ("", 0, 0)
                )
        records = []
        query_index = state["query_offsets"][context_index]
        wanted_question_ids = state["wanted_question_ids"]
        for query_data in state["query_answer_pairs"][context_index]:
            query, answer, qa_pair_id, eval_metadata = _unpack_native_query_data(
                query_data
            )
            question_id = _native_query_question_id(qa_pair_id, eval_metadata)
            if question_id not in wanted_question_ids:
                query_index += 1
                continue
            agent_output = agent.send_message(
                query,
                memorizing=False,
                query_id=query_index,
                context_id=context_index,
                eval_metadata=eval_metadata,
            )
            if not isinstance(agent_output, dict):
                raise TypeError(
                    f"Native agent returned {type(agent_output).__name__}, expected dict"
                )
            record = dict(agent_output)
            if state["baseline"] == "mem0":
                search_seconds = getattr(
                    agent.memory, "_repeatmem_last_search_seconds", None
                )
                if not isinstance(search_seconds, (int, float)):
                    raise RuntimeError(
                        "Mem0 search duration was not captured for this query"
                    )
                record["retrieval_search_seconds"] = float(search_seconds)
            record.update(
                {
                    "answer": answer,
                    "query": query,
                    "query_id": query_index,
                    "context_id": context_index,
                    "qa_pair_id": qa_pair_id,
                    "eval_metadata": eval_metadata,
                }
            )
            if not isinstance(record.get("retrieved_source_id_groups"), list):
                raise ValueError(
                    f"Native result has no provenance groups: {question_id}"
                )
            records.append(record)
            query_index += 1

        if not records:
            raise ValueError(
                f"Context {context_index} produced no selected native query records"
            )
        checkpoint_path = (
            Path(state["checkpoint_root"]) / f"context_{context_index:06d}.json"
        )
        atomic_write_json(
            checkpoint_path,
            {
                "schema_version": "repeatmem.native-inference-checkpoint.v1",
                "fingerprint": state["fingerprint"],
                "context_index": context_index,
                "records": records,
            },
        )
        payload = {
            "ok": True,
            "context_index": context_index,
            "checkpoint": str(checkpoint_path),
            "question_ids": [
                _result_question_id(record) for record in records
            ],
            "pid": os.getpid(),
            "duration_seconds": time.monotonic() - started,
        }
    except BaseException as exc:
        payload = {
            "ok": False,
            "context_index": context_index,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    try:
        send_connection.send(payload)
    finally:
        send_connection.close()


def _run_isolated_baseline_inference_tasks(
    context_indices: Sequence[int], max_workers: int
):
    """Yield completed native inference tasks while isolating abrupt exits."""
    process_context = multiprocessing.get_context("fork")
    pending = iter(context_indices)
    active: dict[Any, tuple[Any, int]] = {}
    exhausted = False

    def fill_slots() -> None:
        nonlocal exhausted
        while not exhausted and len(active) < max_workers:
            try:
                context_index = next(pending)
            except StopIteration:
                exhausted = True
                break
            receive_connection, send_connection = process_context.Pipe(duplex=False)
            process = process_context.Process(
                target=_baseline_inference_process_entry,
                args=(send_connection, context_index),
            )
            process.start()
            send_connection.close()
            active[receive_connection] = (process, context_index)

    fill_slots()
    try:
        while active:
            ready_connections = wait_for_connections(list(active), timeout=0.5)
            for connection in ready_connections:
                process, context_index = active.pop(connection)
                try:
                    payload = connection.recv()
                except EOFError:
                    process.join()
                    payload = {
                        "ok": False,
                        "context_index": context_index,
                        "error_type": "WorkerExit",
                        "error": (
                            "Native inference worker exited before returning a result "
                            f"(pid={process.pid}, exitcode={process.exitcode})"
                        ),
                    }
                finally:
                    connection.close()
                process.join()
                yield payload
                fill_slots()
    finally:
        for connection, (process, _) in active.items():
            connection.close()
            if process.is_alive():
                process.terminate()
            process.join()


def _native_source_matches(
    payload: dict[str, Any],
    *,
    baseline: str,
    agent_config: dict[str, Any],
    dataset_path: Path,
    top_k: int,
) -> bool:
    candidate_agent = payload.get("agent_config") or {}
    candidate_dataset = payload.get("dataset_config") or {}
    source_value = str(candidate_dataset.get("test_files") or "").strip()
    try:
        source_path = Path(source_value).expanduser().resolve()
        same_dataset = source_path.is_file() and file_hash(source_path) == file_hash(
            dataset_path
        )
    except OSError:
        same_dataset = False
    return (
        BASELINE_AGENT_MARKERS[baseline]
        in str(candidate_agent.get("agent_name") or "").casefold()
        and candidate_agent.get("model") == agent_config.get("model")
        and int(candidate_agent.get("retrieve_num") or 0) >= top_k
        and same_dataset
        and bool(candidate_dataset.get("include_question_date_in_query"))
    )


def _valid_cached_native_record(
    record: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    return (
        record.get("status") != "failed"
        and int(record.get("context_id", -1)) == expected["context_index"]
        and record.get("query") == expected["query"]
        and isinstance(record.get("retrieved_source_id_groups"), list)
        and (
            not expected.get("require_search_timing")
            or isinstance(record.get("retrieval_search_seconds"), (int, float))
        )
    )


def _run_parallel_baseline_inference(
    *,
    baseline: str,
    memorydata_root: Path,
    native_root: Path,
    agent_config: dict[str, Any],
    dataset_config: dict[str, Any],
    dataset_path: Path,
    entries: Sequence[dict[str, Any]],
    top_k: int,
    workers: int,
    load_existing_only: bool = True,
    force_rebuild: bool = False,
) -> Path:
    """Query independent native indexes concurrently with resumable checkpoints."""
    memorydata_root = memorydata_root.expanduser().resolve()
    original_cwd = Path.cwd()
    if str(memorydata_root) not in sys.path:
        sys.path.insert(0, str(memorydata_root))
    try:
        os.chdir(memorydata_root)
        _expose_memorydata_methods(memorydata_root)
        from utils.initialization import (
            create_agent_and_fetch_data,
            generate_agent_save_folder,
            initialize_and_memorize_agent,
        )

        if any(entry.get("qa_pairs") is not None for entry in entries):
            context_chunks, query_answer_pairs = memorydata_runtime(entries)
        else:
            _, context_chunks, query_answer_pairs = create_agent_and_fetch_data(
                agent_config, dataset_config
            )
    finally:
        os.chdir(original_cwd)

    if len(context_chunks) != len(query_answer_pairs):
        raise ValueError("MemoryData context/query collection length mismatch")

    query_offsets = []
    query_offset = 0
    expected_by_question: dict[str, dict[str, Any]] = {}
    questions = flatten_questions(entries)
    wanted_question_ids = {
        str(question["question_id"]) for question in questions
    }
    for context_index, context_queries in enumerate(query_answer_pairs):
        query_offsets.append(query_offset)
        for query_data in context_queries:
            query, _, qa_pair_id, eval_metadata = _unpack_native_query_data(
                query_data
            )
            question_id = _native_query_question_id(qa_pair_id, eval_metadata)
            if question_id in wanted_question_ids:
                if question_id in expected_by_question:
                    raise ValueError(
                        f"MemoryData returned duplicate question ID: {question_id}"
                    )
                expected_by_question[question_id] = {
                    "context_index": context_index,
                    "query": query,
                    "require_search_timing": baseline == "mem0",
                }
            query_offset += 1
    if set(expected_by_question) != wanted_question_ids:
        missing = sorted(wanted_question_ids - set(expected_by_question))
        raise ValueError(
            f"MemoryData did not load {len(missing)} selected questions: {missing[:10]}"
        )

    fingerprint = stable_hash(
        {
            "baseline": baseline,
            "agent_name": agent_config.get("agent_name"),
            "model": agent_config.get("model"),
            "retrieve_num": agent_config.get("retrieve_num"),
            "dataset_sha256": file_hash(dataset_path),
            "include_question_date_in_query": dataset_config.get(
                "include_question_date_in_query"
            ),
        }
    )
    checkpoint_root = native_root / "inference_checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    combined_path = native_root / "parallel" / f"{baseline}_parallel_results.json"
    report_path = native_root.parent / "native_inference_report.json"

    records_by_question: dict[str, dict[str, Any]] = {}
    for candidate in sorted(native_root.rglob("*_results.json")):
        try:
            payload = load_json(candidate)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not _native_source_matches(
            payload,
            baseline=baseline,
            agent_config=agent_config,
            dataset_path=dataset_path,
            top_k=top_k,
        ):
            continue
        for record in payload.get("data") or []:
            question_id = _result_question_id(record)
            expected = expected_by_question.get(question_id)
            if expected and _valid_cached_native_record(record, expected):
                records_by_question[question_id] = record

    for checkpoint_path in sorted(checkpoint_root.glob("context_*.json")):
        try:
            checkpoint = load_json(checkpoint_path)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if (
            checkpoint.get("schema_version")
            != "repeatmem.native-inference-checkpoint.v1"
            or checkpoint.get("fingerprint") != fingerprint
        ):
            continue
        for record in checkpoint.get("records") or []:
            question_id = _result_question_id(record)
            expected = expected_by_question.get(question_id)
            if expected and _valid_cached_native_record(record, expected):
                records_by_question[question_id] = record

    selected_contexts = sorted(
        {item["context_index"] for item in expected_by_question.values()}
    )
    pending_contexts = [
        context_index
        for context_index in selected_contexts
        if any(
            question_id not in records_by_question
            for question_id, expected in expected_by_question.items()
            if expected["context_index"] == context_index
        )
    ]
    effective_workers = min(workers, len(pending_contexts)) if pending_contexts else 0
    report: dict[str, Any] = {
        "schema_version": "repeatmem.native-inference-report.v1",
        "created_at": utc_now(),
        "baseline": baseline,
        "configured_workers": workers,
        "effective_workers": effective_workers,
        "selected_context_count": len(selected_contexts),
        "cached_question_count": len(records_by_question),
        "pending_context_count": len(pending_contexts),
        "items": [],
    }
    atomic_write_json(report_path, report)
    print(
        f"[baseline inference] {baseline}: contexts={len(selected_contexts)} "
        f"cached={len(records_by_question)} pending={len(pending_contexts)} "
        f"workers={effective_workers}",
        flush=True,
    )

    started = time.monotonic()
    failures = []
    if pending_contexts:
        _BASELINE_INFERENCE_WORKER_STATE.clear()
        _BASELINE_INFERENCE_WORKER_STATE.update(
            {
                "baseline": baseline,
                "memorydata_root": str(memorydata_root),
                "agent_config": agent_config,
                "dataset_config": dataset_config,
                "context_chunks": context_chunks,
                "query_answer_pairs": query_answer_pairs,
                "query_offsets": query_offsets,
                "total_contexts": len(context_chunks),
                "wanted_question_ids": wanted_question_ids,
                "checkpoint_root": str(checkpoint_root),
                "fingerprint": fingerprint,
                "load_existing_only": load_existing_only,
                "force_rebuild": force_rebuild,
                "generate_agent_save_folder": generate_agent_save_folder,
                "initialize_and_memorize_agent": initialize_and_memorize_agent,
            }
        )
        completed = 0
        for worker_result in _run_isolated_baseline_inference_tasks(
            pending_contexts, effective_workers
        ):
            completed += 1
            report_item = dict(worker_result)
            if worker_result.get("ok"):
                checkpoint = load_json(Path(worker_result["checkpoint"]))
                for record in checkpoint["records"]:
                    question_id = _result_question_id(record)
                    expected = expected_by_question.get(question_id)
                    if not expected or not _valid_cached_native_record(
                        record, expected
                    ):
                        raise ValueError(
                            f"Invalid native worker checkpoint: {question_id}"
                        )
                    records_by_question[question_id] = record
                print(
                    f"[{completed}/{len(pending_contexts)} complete] {baseline} "
                    f"context={worker_result['context_index']} "
                    f"pid={worker_result['pid']} "
                    f"seconds={worker_result['duration_seconds']:.1f}",
                    flush=True,
                )
            else:
                failures.append(worker_result)
                print(
                    f"[{completed}/{len(pending_contexts)} failed] {baseline} "
                    f"context={worker_result['context_index']}: "
                    f"{worker_result['error_type']}: {worker_result['error']}",
                    file=sys.stderr,
                    flush=True,
                )
            report["items"].append(report_item)
            atomic_write_json(report_path, report)

    missing_question_ids = wanted_question_ids - set(records_by_question)
    if failures or missing_question_ids:
        raise RuntimeError(
            f"{baseline} native inference incomplete: failures={len(failures)}, "
            f"missing={len(missing_question_ids)}; see {report_path}"
        )

    ordered_records = [
        records_by_question[str(question["question_id"])] for question in questions
    ]
    if baseline == "mem0":
        search_seconds = sorted(
            float(record["retrieval_search_seconds"])
            for record in ordered_records
        )
        report["retrieval_search_latency"] = {
            "measurement": "Mem0 Memory.search() wall time; excludes answer generation",
            "query_count": len(search_seconds),
            "total_seconds": round(sum(search_seconds), 6),
            "mean_seconds": round(statistics.fmean(search_seconds), 6)
            if search_seconds
            else None,
            "median_seconds": round(statistics.median(search_seconds), 6)
            if search_seconds
            else None,
            "p95_seconds": round(
                search_seconds[max(0, math.ceil(0.95 * len(search_seconds)) - 1)],
                6,
            )
            if search_seconds
            else None,
        }
    duration_seconds = time.monotonic() - started
    payload = {
        "agent_config": agent_config,
        "dataset_config": dataset_config,
        "data": ordered_records,
        "metrics": {},
        "time_cost": [duration_seconds],
        "averaged_metrics": {},
        "parallel_inference": {
            "workers": workers,
            "effective_workers": effective_workers,
            "cached_question_count": report["cached_question_count"],
            "executed_context_count": len(pending_contexts),
            "duration_seconds": duration_seconds,
            "checkpoint_root": str(checkpoint_root),
        },
    }
    atomic_write_json(combined_path, payload)
    report["completed_at"] = utc_now()
    report["duration_seconds"] = duration_seconds
    report["output"] = str(combined_path)
    atomic_write_json(report_path, report)
    return combined_path


def cmd_run_baseline(args: argparse.Namespace) -> int:
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_path = args.dataset.expanduser().resolve()
    cached_output = output_root / "retrieval.json"
    if getattr(args, "reuse_result", False) and args.force:
        raise ValueError("--reuse-result cannot be combined with --force")
    if getattr(args, "reuse_result", False):
        if cached_output.is_file():
            try:
                validate_cached_baseline_retrieval(
                    path=cached_output,
                    baseline=args.baseline,
                    dataset_path=dataset_path,
                    safe_path=args.safe_corpus.expanduser().resolve(),
                    mapping_path=args.mapping.expanduser().resolve(),
                    top_k=args.top_k,
                )
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                print(
                    f"[baseline cache] {args.baseline}: miss ({exc}); "
                    "running native baseline",
                    flush=True,
                )
            else:
                print(
                    f"[baseline cache] {args.baseline}: hit {cached_output}",
                    flush=True,
                )
                print(
                    json.dumps(
                        {
                            "output": str(cached_output),
                            "cache_reused": True,
                        },
                        indent=2,
                    )
                )
                return 0
        else:
            print(
                f"[baseline cache] {args.baseline}: miss "
                f"({cached_output} does not exist); running native baseline",
                flush=True,
            )
    entries, _, _ = entries_for_mapping(
        dataset_path=dataset_path,
        safe_path=args.safe_corpus.expanduser().resolve(),
        mapping_path=args.mapping.expanduser().resolve(),
    )
    native_root = output_root / "native"

    if args.index_manifest:
        if args.force:
            raise ValueError("--force cannot be used with --index-manifest")
        agent, dataset_config, native_artifact_root, index_root = (
            _indexed_baseline_configuration(
                manifest_path=args.index_manifest,
                baseline=args.baseline,
                dataset_path=dataset_path,
                required_question_ids=[str(entry["question_id"]) for entry in entries],
            )
        )
        agent.pop("agent_variant_tag", None)
        dataset_config["test_files"] = str(dataset_path)
        dataset_config["max_test_samples"] = len(load_dataset(dataset_path))
        dataset_config["include_question_date_in_query"] = True
        dataset_config["tag"] = "repeatmem_indexed"
        print(f"Using existing native index: {index_root}")
    else:
        agent = _load_yaml(args.agent_config.expanduser().resolve())
        marker = BASELINE_AGENT_MARKERS[args.baseline]
        if marker not in str(agent.get("agent_name") or "").casefold():
            raise ValueError("Agent config does not match requested baseline")
        agent["agent_variant_tag"] = f"repeatmem-{args.baseline}-k{args.top_k}"
        native_artifact_root = native_root
        prepared_dataset = output_root / "dataset.json"
        atomic_write_json(prepared_dataset, entries)
        benchmark_name = str(
            entries[0].get("benchmark") or "longmemeval"
        ).casefold()
        dataset_variant = file_hash(prepared_dataset)[:12]
        dataset_config = {
            "dataset": benchmark_name,
            "sub_dataset": (
                f"{benchmark_name}_repeatmem_{args.baseline}_{dataset_variant}"
            ),
            "test_files": str(prepared_dataset),
            "chunk_size": int(agent.get("agent_chunk_size") or 4096),
            "context_max_length": int(agent.get("input_length_limit") or 400000),
            "generation_max_length": 100,
            "max_test_samples": len(entries),
            "debug": False,
            "seed": 20260722,
            "demo_files": "",
            "use_chat_template": True,
            "shots": 0,
            "include_question_date_in_query": True,
            "tag": f"repeatmem_{args.baseline}_k{args.top_k}",
        }

    agent["artifact_root"] = str(native_artifact_root)
    agent["retrieve_num"] = args.top_k
    agent["output_dir"] = str(native_root / "outputs" / args.baseline)
    prepared_agent = output_root / "agent_config.json"
    dataset_config_path = output_root / "dataset_config.json"
    atomic_write_json(prepared_agent, agent)
    atomic_write_json(dataset_config_path, dataset_config)
    if args.index_manifest:
        atomic_write_json(
            output_root / "native_command.json",
            {
                "mode": "parallel_existing_index_inference",
                "workers": args.workers,
                "memorydata_root": str(
                    args.memorydata_root.expanduser().resolve()
                ),
                "existing_index_only": True,
                "secrets_in_command": False,
            },
        )
        native_result = _run_parallel_baseline_inference(
            baseline=args.baseline,
            memorydata_root=args.memorydata_root,
            native_root=native_root,
            agent_config=agent,
            dataset_config=dataset_config,
            dataset_path=dataset_path,
            entries=entries,
            top_k=args.top_k,
            workers=args.workers,
        )
    else:
        atomic_write_json(
            output_root / "native_command.json",
            {
                "mode": "parallel_build_or_reuse_and_infer",
                "workers": args.workers,
                "memorydata_root": str(args.memorydata_root.expanduser().resolve()),
                "existing_index_only": False,
                "secrets_in_command": False,
            },
        )
        native_result = _run_parallel_baseline_inference(
            baseline=args.baseline,
            memorydata_root=args.memorydata_root,
            native_root=native_root,
            agent_config=agent,
            dataset_config=dataset_config,
            dataset_path=dataset_path,
            entries=entries,
            top_k=args.top_k,
            workers=args.workers,
            load_existing_only=False,
            force_rebuild=args.force,
        )

    standardized = standardize_baseline_results(
        baseline=args.baseline,
        source_path=native_result,
        dataset_path=dataset_path,
        safe_path=args.safe_corpus.expanduser().resolve(),
        mapping_path=args.mapping.expanduser().resolve(),
        top_k=args.top_k,
    )
    output = cached_output
    atomic_write_json(output, standardized)
    print(
        json.dumps(
            {"output": str(output), "native_result": str(native_result)}, indent=2
        )
    )
    return 0


def load_replay_selections(
    path: Path,
    *,
    expected_provenance: dict[str, Any] | None = None,
) -> dict[str, list[str] | str]:
    payload = load_json(path)
    if expected_provenance is not None:
        if not isinstance(payload, dict):
            raise ValueError("Automatic selection cache must be a JSON object")
        if payload.get("schema_version") != "repeatmem.selection-cache.v2":
            raise ValueError(
                "Automatic selection cache has no compatible provenance; "
                "remove it or use --selection-replay explicitly"
            )
        observed = payload.get("provenance")
        if not isinstance(observed, dict):
            raise ValueError("Automatic selection cache has no provenance object")
        mismatches = [
            key
            for key, value in expected_provenance.items()
            if observed.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                "Automatic selection cache provenance mismatch: "
                + ", ".join(mismatches)
            )
    if isinstance(payload, dict) and isinstance(payload.get("selections"), dict):
        payload = payload["selections"]
    if not isinstance(payload, dict):
        raise ValueError("Selection replay must be a corpus_id -> entity_ids object")
    result: dict[str, list[str] | str] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            value = value.get("selection_expression")
        if isinstance(value, str) and value.strip():
            result[str(key)] = value.strip()
        elif isinstance(value, list):
            result[str(key)] = dedupe(value)
        else:
            raise ValueError(
                f"Selection replay value must be an expression string or entity ID list: {key}"
            )
    return result


def selection_cache_provenance(
    *,
    dataset_path: Path,
    safe: dict[str, Any],
    mapping_path: Path,
    index_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Inputs that make a query-to-expression selection cache reusable."""

    return {
        "selection_language": SELECTION_LANGUAGE,
        "dataset_sha256": file_hash(dataset_path),
        "safe_corpus_sha256": stable_hash(safe),
        "mapping_sha256": file_hash(mapping_path),
        "index_sha256": file_hash(index_path),
        "selector_model": args.selector_model,
        "selector_reasoning_effort": args.selector_reasoning_effort,
        "selector_max_completion_tokens": args.selector_max_completion_tokens,
        "selector_validation_retries": args.selector_validation_retries,
        "llm_provider": args.llm_provider,
        "base_url": args.base_url,
    }


def selection_cache_payload(
    selections: dict[str, list[str] | str],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "repeatmem.selection-cache.v2",
        "updated_at": utc_now(),
        "provenance": provenance,
        "selections": selections,
    }


def cmd_augment(args: argparse.Namespace) -> int:
    dataset_path = args.dataset.expanduser().resolve()
    entries, safe, mapping = entries_for_mapping(
        dataset_path=dataset_path,
        safe_path=args.safe_corpus.expanduser().resolve(),
        mapping_path=args.mapping.expanduser().resolve(),
    )
    index = RepeatIndex.load(args.index)
    if index.payload.get("safe_corpus_sha256") != stable_hash(safe):
        raise ValueError("RepeatMem index does not belong to the safe corpus")
    baseline = load_json(args.baseline_retrieval)
    if baseline.get("schema_version") != "repeatmem.baseline-retrieval.v1":
        raise ValueError("Unsupported baseline retrieval schema")
    if baseline.get("dataset_sha256") != file_hash(dataset_path):
        raise ValueError("Baseline retrieval dataset hash mismatch")
    native_retrieval_depth = int(baseline.get("top_k") or 0)
    top_k = args.top_k if args.top_k is not None else min(10, native_retrieval_depth)
    if top_k <= 0 or top_k > native_retrieval_depth:
        raise ValueError(
            "Augmentation top_k must be positive and no larger than native depth"
        )
    questions = flatten_questions(entries)
    by_question = {
        str(row.get("question_id") or row["corpus_id"]): row
        for row in baseline.get("records") or []
    }
    expected_question_ids = {str(row["question_id"]) for row in questions}
    if set(by_question) != expected_question_ids:
        raise ValueError("Baseline retrieval question IDs differ from prepared dataset")
    provenance = selection_cache_provenance(
        dataset_path=dataset_path,
        safe=safe,
        mapping_path=args.mapping.expanduser().resolve(),
        index_path=args.index.expanduser().resolve(),
        args=args,
    )
    cache_path = (
        args.selection_cache.expanduser().resolve()
        if args.selection_cache
        else None
    )
    if args.refresh_selection_cache and cache_path is None:
        raise ValueError("--refresh-selection-cache requires --selection-cache")
    replay_source = (
        args.selection_replay.expanduser().resolve()
        if args.selection_replay
        else cache_path
        if cache_path is not None
        and cache_path.is_file()
        and not args.refresh_selection_cache
        else None
    )
    replay = (
        load_replay_selections(
            replay_source,
            expected_provenance=(provenance if replay_source == cache_path else None),
        )
        if replay_source is not None
        else {}
    )
    if args.selection_replay and set(replay) != set(by_question):
        raise ValueError("Selection replay question IDs differ from baseline")
    unknown_replay_ids = set(replay) - expected_question_ids
    if unknown_replay_ids:
        raise ValueError("Selection cache contains question IDs outside the dataset")
    missing_selection_ids = expected_question_ids - set(replay)
    client = require_client(args) if missing_selection_ids else None
    output_root = args.output_root.expanduser().resolve()
    records = []
    replay_selections: dict[str, list[str] | str] = dict(replay)
    progress = tqdm(
        questions,
        desc=(
            f"RepeatMem selector ({baseline['baseline']}, "
            f"uncached={len(missing_selection_ids)})"
            if missing_selection_ids
            else f"RepeatMem cached selection ({baseline['baseline']})"
        ),
        unit="query",
        dynamic_ncols=True,
        file=sys.stderr,
    )
    for question in progress:
        question_id = str(question["question_id"])
        corpus_id = str(question["corpus_id"])
        rows = index.rows(corpus_id)
        if question_id in replay:
            replay_selection = replay[question_id]
            if isinstance(replay_selection, str):
                evaluation = index.evaluate_expression(
                    corpus_id=corpus_id,
                    expression=replay_selection,
                )
                selected = list(evaluation.referenced_entity_ids)
                selected_opaque = list(evaluation.ranked_document_ids)
                selection_ranking = list(evaluation.ranking_details)
                selection_expression = evaluation.expression
                selection_trace = {
                    "stage": "repeatmem_query_selection_expression",
                    "selection_language": SELECTION_LANGUAGE,
                    "selector_called": False,
                    "replayed": True,
                    "selection_replay": str(replay_source),
                    "selection_expression": selection_expression,
                    "selected_entity_ids": selected,
                    "referenced_entity_ids": selected,
                    "positive_entity_ids": list(evaluation.positive_entity_ids),
                    "negative_entity_ids": list(evaluation.negative_entity_ids),
                    "truth_cubes": list(evaluation.truth_cubes),
                    "strict_selected_opaque_document_ids": list(
                        evaluation.document_ids
                    ),
                    "repeatmem_ranking": list(evaluation.ranking_details),
                    "selected_opaque_document_ids": selected_opaque,
                }
            else:
                selected = replay_selection
                validate_selected_entity_ids({"related_entity_ids": selected}, rows)
                selected_opaque = None
                selection_ranking = None
                selection_expression = None
                selection_trace = {
                    "stage": "repeatmem_query_entity_selection",
                    "selector_called": False,
                    "replayed": True,
                    "legacy_entity_union_replay": True,
                    "selection_replay": str(replay_source),
                    "selected_entity_ids": selected,
                }
        else:
            assert client is not None
            try:
                selected, selection_trace = index.select(
                    corpus_id=corpus_id,
                    query=build_question_query(question),
                    client=client,
                    model=args.selector_model,
                    reasoning_effort=args.selector_reasoning_effort,
                    max_completion_tokens=args.selector_max_completion_tokens,
                    validation_retries=args.selector_validation_retries,
                )
                selected_opaque = list(
                    selection_trace["selected_opaque_document_ids"]
                )
                selection_ranking = list(selection_trace["repeatmem_ranking"])
                selection_expression = str(
                    selection_trace["selection_expression"]
                )
            except ValueError as exc:
                # A malformed selector response must not abort the benchmark.
                # Selecting no RepeatMem rows makes the augmented condition use
                # exactly the native baseline retriever's documents.
                selected = []
                selected_opaque = []
                selection_ranking = []
                selection_expression = "none()"
                selection_trace = {
                    "stage": "repeatmem_query_selection_expression",
                    "selection_language": SELECTION_LANGUAGE,
                    "selector_called": True,
                    "selection_expression": selection_expression,
                    "selected_entity_ids": [],
                    "referenced_entity_ids": [],
                    "positive_entity_ids": [],
                    "negative_entity_ids": [],
                    "truth_cubes": [],
                    "strict_selected_opaque_document_ids": [],
                    "repeatmem_ranking": [],
                    "selected_opaque_document_ids": [],
                    "fallback": "baseline_retrieval",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "validation_attempts": getattr(exc, "attempts", []),
                }
                tqdm.write(
                    f"[selector fallback] {question_id}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
        selection_path = output_root / "selections" / f"{question_id}.json"
        atomic_write_json(selection_path, selection_trace)
        replay_selections[question_id] = (
            selection_expression if selection_expression is not None else list(selected)
        )
        if cache_path is not None and question_id in missing_selection_ids:
            # Checkpoint every newly generated expression so an interrupted run
            # resumes without paying for completed selector calls again.
            atomic_write_json(
                cache_path,
                selection_cache_payload(replay_selections, provenance),
            )
        opaque_to_original, order = document_maps(mapping, corpus_id)
        baseline_ranked = by_question[question_id]["baseline_ranked_document_ids"]
        baseline_ids, baseline_trace = compose_retrieval(
            rows=rows,
            selected_entity_ids=[],
            opaque_to_original=opaque_to_original,
            document_order=order,
            baseline_ranked_ids=baseline_ranked,
            top_k=top_k,
            rrf_kappa=args.rrf_kappa,
        )
        augmented_ids, augmented_trace = compose_retrieval(
            rows=rows,
            selected_entity_ids=selected,
            opaque_to_original=opaque_to_original,
            document_order=order,
            baseline_ranked_ids=baseline_ranked,
            top_k=top_k,
            selected_opaque_document_ids=selected_opaque,
            selection_expression=selection_expression,
            repeatmem_ranking=selection_ranking,
            rrf_kappa=args.rrf_kappa,
        )
        records.append(
            {
                "question_id": question_id,
                "corpus_id": corpus_id,
                "baseline": baseline["baseline"],
                "query": build_question_query(question),
                "selection_trace": str(selection_path),
                "conditions": {
                    "baseline": {
                        "document_ids": baseline_ids,
                        "ranked_document_ids": baseline_trace[
                            "fused_document_ids_within_budget"
                        ],
                        "retrieval": baseline_trace,
                    },
                    "baseline_repeatmem": {
                        "document_ids": augmented_ids,
                        "ranked_document_ids": augmented_trace[
                            "fused_document_ids_within_budget"
                        ],
                        "retrieval": augmented_trace,
                    },
                },
            }
        )
    replay_path = output_root / "selection-replay.json"
    payload = {
        "schema_version": "repeatmem.comparison-retrieval.v1",
        "created_at": utc_now(),
        "baseline": baseline["baseline"],
        "dataset": str(dataset_path),
        "dataset_sha256": file_hash(dataset_path),
        "safe_corpus_sha256": stable_hash(safe),
        "mapping_sha256": file_hash(args.mapping),
        "index": str(args.index.resolve()),
        "index_sha256": file_hash(args.index),
        "baseline_retrieval": str(args.baseline_retrieval.resolve()),
        "baseline_retrieval_sha256": file_hash(args.baseline_retrieval),
        "native_retrieval_depth": native_retrieval_depth,
        "top_k": top_k,
        "selection_language": SELECTION_LANGUAGE,
        "repeatmem_ranking_policy": "truth_distance_idf",
        "rrf_kappa": args.rrf_kappa,
        "selector_model": args.selector_model,
        "selector_llm_provider": args.llm_provider,
        "selector_base_url": args.base_url,
        "selector_called": bool(missing_selection_ids),
        "selection_replay": (
            str(replay_source) if replay_source is not None else None
        ),
        "selection_cache": str(cache_path) if cache_path is not None else None,
        "same_final_original_document_budget": True,
        "generated_selection_replay": str(replay_path),
        "records": records,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    replay_payload = selection_cache_payload(replay_selections, provenance)
    atomic_write_json(replay_path, replay_payload)
    if cache_path is not None:
        atomic_write_json(cache_path, replay_payload)
    atomic_write_json(output_root / "retrieval.json", payload)
    print(
        json.dumps(
            {
                "output": str(output_root / "retrieval.json"),
                "baseline": payload["baseline"],
                "record_count": len(records),
            },
            indent=2,
        )
    )
    return 0


def answer_messages(
    entry: dict[str, Any], document_ids: Sequence[str]
) -> list[dict[str, str]]:
    ids = entry.get("haystack_session_ids") or []
    dates = entry.get("haystack_dates") or []
    sessions = entry.get("haystack_sessions") or []
    if not (len(ids) == len(dates) == len(sessions)):
        raise ValueError(f"LongMemEval session mismatch: {entry.get('question_id')}")
    session_by_id = {
        str(session_id): render_session(
            str(session_id), str(dates[index]), sessions[index]
        )
        for index, session_id in enumerate(ids)
    }
    unknown = set(document_ids) - set(session_by_id)
    if unknown:
        raise ValueError(f"Answer document IDs missing from dataset: {sorted(unknown)}")
    evidence = "\n\n".join(session_by_id[value] for value in document_ids)
    prompt = (
        "Retrieved conversation sessions:\n\n"
        f"{evidence or '(No sessions retrieved.)'}\n\n"
        f"{build_question_query(entry)}\n\n"
        "Answer:"
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": prompt},
    ]


def cmd_answer(args: argparse.Namespace) -> int:
    retrieval = load_json(args.retrieval)
    if retrieval.get("schema_version") != "repeatmem.comparison-retrieval.v1":
        raise ValueError("Unsupported comparison retrieval schema")
    dataset_path = args.dataset.expanduser().resolve()
    if retrieval.get("dataset_sha256") != file_hash(dataset_path):
        raise ValueError("Answer dataset hash mismatch")
    dataset = load_dataset(dataset_path)
    by_id = {
        str(row["question_id"]): row for row in flatten_questions(dataset)
    }
    client = require_client(args)
    output_root = args.output_root.expanduser().resolve()
    records = []
    for record in retrieval["records"]:
        question_id = str(record.get("question_id") or record["corpus_id"])
        corpus_id = record["corpus_id"]
        entry = by_id[question_id]
        results: dict[str, Any] = {}
        prompt_cache: dict[str, tuple[str, dict[str, Any]]] = {}
        for condition in ("baseline", "baseline_repeatmem"):
            document_ids = record["conditions"][condition]["document_ids"]
            ranked_document_ids = record["conditions"][condition][
                "ranked_document_ids"
            ]
            messages = answer_messages(entry, document_ids)
            prompt_sha = stable_hash(messages)
            result_path = output_root / condition / question_id / "result.json"
            if result_path.is_file() and not args.force:
                cached = load_json(result_path)
                if (
                    cached.get("prompt_sha256") == prompt_sha
                    and cached.get("model") == args.answer_model
                    and cached.get("reasoning_effort")
                    == args.answer_reasoning_effort
                    and cached.get("max_completion_tokens")
                    == args.answer_max_completion_tokens
                    and cached.get("ranked_document_ids") == ranked_document_ids
                ):
                    results[condition] = cached
                    prompt_cache[prompt_sha] = (
                        str(cached["prediction"]),
                        {"reused_from_disk": True},
                    )
                    continue
            if prompt_sha in prompt_cache:
                prediction, source_trace = prompt_cache[prompt_sha]
                trace = {
                    "stage": "repeatmem_answer",
                    "reused_identical_prompt": True,
                    "source_trace": source_trace,
                }
            else:
                prediction, trace = client.chat(
                    stage="repeatmem_answer",
                    model=args.answer_model,
                    messages=messages,
                    max_completion_tokens=args.answer_max_completion_tokens,
                    reasoning_effort=args.answer_reasoning_effort,
                    json_mode=False,
                )
                prompt_cache[prompt_sha] = (prediction, trace)
            result = {
                "question_id": question_id,
                "corpus_id": corpus_id,
                "baseline": retrieval["baseline"],
                "condition": condition,
                "model": args.answer_model,
                "reasoning_effort": args.answer_reasoning_effort,
                "max_completion_tokens": args.answer_max_completion_tokens,
                "document_ids": document_ids,
                "ranked_document_ids": ranked_document_ids,
                "prompt_sha256": prompt_sha,
                "messages": messages,
                "prediction": prediction,
                "trace": trace,
                "repeatmem_entity_values_in_prompt": False,
            }
            atomic_write_json(result_path, result)
            results[condition] = result
        records.append(
            {
                "question_id": question_id,
                "corpus_id": corpus_id,
                "conditions": results,
            }
        )
    payload = {
        "schema_version": "repeatmem.answers.v1",
        "created_at": utc_now(),
        "baseline": retrieval["baseline"],
        "dataset": str(dataset_path),
        "dataset_sha256": file_hash(dataset_path),
        "retrieval": str(args.retrieval.resolve()),
        "retrieval_sha256": file_hash(args.retrieval),
        "answer_model": args.answer_model,
        "answer_reasoning_effort": args.answer_reasoning_effort,
        "same_answer_configuration": True,
        "records": records,
    }
    atomic_write_json(output_root / "answers.json", payload)
    print(
        json.dumps(
            {"output": str(output_root / "answers.json"), "records": len(records)},
            indent=2,
        )
    )
    return 0


def retrieval_metrics(
    retrieved: Sequence[str], oracle: Sequence[str]
) -> dict[str, Any]:
    retrieved = dedupe(retrieved)
    oracle = dedupe(oracle)
    retrieved_set = set(retrieved)
    oracle_set = set(oracle)
    hits = [value for value in oracle if value in retrieved_set]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, document_id in enumerate(retrieved[:10], start=1)
        if document_id in oracle_set
    )
    ideal_hits = min(len(oracle), min(10, len(retrieved)))
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)
    )
    return {
        "oracle_session_ids": oracle,
        "retrieved_session_ids": retrieved,
        "oracle_hits": hits,
        "oracle_misses": [value for value in oracle if value not in retrieved_set],
        "oracle_recall": len(hits) / len(oracle) if oracle else None,
        "ndcg_at_10": dcg / ideal_dcg if oracle and ideal_dcg else None,
        "oracle_precision": (
            len(hits) / len(retrieved)
            if retrieved
            else (1.0 if not oracle else 0.0)
        ),
        "full_coverage": oracle_set.issubset(retrieved_set),
        "any_hit": bool(oracle_set & retrieved_set),
        "retrieved_session_count": len(retrieved),
    }


def _memorydata_metrics(memorydata_root: Path):
    root = str(memorydata_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from utils.eval_other_utils import calculate_metrics
    except Exception as exc:
        raise RuntimeError(
            "Could not import MemoryData's evaluation metrics; use its Python environment."
        ) from exc
    return calculate_metrics


def _choice_label(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text in {"A", "B", "C", "D"}:
        return text
    match = re.search(r"(?:^|[^A-Z])([ABCD])(?:[^A-Z]|$)", text)
    return match.group(1) if match else ""


def _beam_rubric_metrics(
    *,
    client: OpenAIClient,
    args: argparse.Namespace,
    question: dict[str, Any],
    prediction: str,
) -> dict[str, Any]:
    rubric = [str(item) for item in question.get("rubric") or [] if str(item).strip()]
    judgments = []
    for criterion in rubric:
        prompt = (
            "Question:\n"
            f"{question.get('question', '')}\n\n"
            "Rubric criterion:\n"
            f"{criterion}\n\n"
            "Response to evaluate:\n"
            f"{prediction}\n\n"
            "Judge semantic compliance, including negative constraints. "
            "Return JSON with score (1.0, 0.5, or 0.0) and reason."
        )
        parsed, trace = client.chat_json(
            stage="beam_rubric_judge",
            model=args.judge_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the BEAM rubric evaluator. Be style-neutral and "
                        "judge only whether the response answers the question and "
                        "satisfies the supplied criterion."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=args.judge_max_completion_tokens,
            reasoning_effort=args.judge_reasoning_effort,
        )
        score = float(parsed.get("score"))
        if score not in (0.0, 0.5, 1.0):
            raise ValueError(f"Invalid BEAM judge score: {score}")
        judgments.append(
            {
                "criterion": criterion,
                "score": score,
                "reason": str(parsed.get("reason") or ""),
                "trace": trace,
            }
        )
    return {
        "beam_rubric_score": (
            statistics.fmean(row["score"] for row in judgments)
            if judgments
            else None
        ),
        "beam_rubric_judgments": judgments,
    }


def summarize(
    rows: Sequence[dict[str, Any]], condition: str
) -> dict[str, Any]:
    subset = [row["conditions"][condition] for row in rows]
    metric_names = sorted(
        {
            name
            for row in subset
            for name, value in (row.get("answer_metrics") or {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    )
    summary: dict[str, Any] = {"question_count": len(subset)}
    for name in metric_names:
        values = [
            float(row["answer_metrics"][name])
            for row in subset
            if row["answer_metrics"].get(name) is not None
        ]
        summary[f"mean_{name}"] = statistics.fmean(values) if values else None
    recalls = [
        float(row["retrieval_metrics"]["oracle_recall"])
        for row in subset
        if row["retrieval_metrics"].get("oracle_recall") is not None
    ]
    summary["mean_oracle_recall"] = (
        statistics.fmean(recalls) if recalls else None
    )
    summary["any_hit_count"] = sum(
        row["retrieval_metrics"]["any_hit"] for row in subset
    )
    oracle_subset = [
        row for row in subset
        if row["retrieval_metrics"].get("oracle_recall") is not None
    ]
    summary["mean_ndcg_at_10"] = (
        statistics.fmean(
            row["retrieval_metrics"]["ndcg_at_10"] for row in oracle_subset
        )
        if oracle_subset
        else None
    )
    summary["full_coverage_count"] = sum(
        row["retrieval_metrics"]["full_coverage"] for row in oracle_subset
    )
    summary["full_coverage_rate"] = (
        summary["full_coverage_count"] / len(oracle_subset)
        if oracle_subset
        else None
    )
    return summary


def cmd_evaluate(args: argparse.Namespace) -> int:
    answers = load_json(args.answers)
    if answers.get("schema_version") != "repeatmem.answers.v1":
        raise ValueError("Unsupported answers schema")
    dataset_path = args.dataset.expanduser().resolve()
    if answers.get("dataset_sha256") != file_hash(dataset_path):
        raise ValueError("Evaluation dataset hash mismatch")
    dataset = load_dataset(dataset_path)
    by_id = {
        str(row["question_id"]): row for row in flatten_questions(dataset)
    }
    calculate_metrics = _memorydata_metrics(args.memorydata_root)
    questions = list(by_id.values())
    judge_client = (
        require_client(args)
        if any(
            str(question.get("benchmark") or "").casefold() == "beam"
            for question in questions
        )
        else None
    )
    rows = []
    for answer_record in answers["records"]:
        question_id = str(answer_record.get("question_id") or answer_record["corpus_id"])
        corpus_id = answer_record["corpus_id"]
        entry = by_id[question_id]
        conditions = {}
        for condition in ("baseline", "baseline_repeatmem"):
            result = answer_record["conditions"][condition]
            answer_metrics = calculate_metrics(
                result["prediction"], entry.get("answer")
            )
            benchmark = str(entry.get("benchmark") or "longmemeval").casefold()
            if benchmark == "membench":
                answer_metrics["choice_accuracy"] = float(
                    _choice_label(result["prediction"])
                    == _choice_label(entry.get("answer"))
                )
                answer_metrics["predicted_choice"] = _choice_label(
                    result["prediction"]
                )
            elif benchmark == "beam":
                assert judge_client is not None
                answer_metrics.update(
                    _beam_rubric_metrics(
                        client=judge_client,
                        args=args,
                        question=entry,
                        prediction=result["prediction"],
                    )
                )
            ranked_document_ids = result.get(
                "ranked_document_ids", result["document_ids"]
            )
            conditions[condition] = {
                "prediction": result["prediction"],
                "document_ids": result["document_ids"],
                "ranked_document_ids": ranked_document_ids,
                "retrieval_metrics": retrieval_metrics(
                    ranked_document_ids,
                    entry.get("answer_session_ids") or [],
                ),
                "answer_metrics": answer_metrics,
            }
        rows.append(
            {
                "question_id": question_id,
                "corpus_id": corpus_id,
                "benchmark": str(entry.get("benchmark") or "longmemeval"),
                "question_type": entry.get("question_type"),
                "conditions": conditions,
            }
        )
    baseline_f1 = {
        row["question_id"]: row["conditions"]["baseline"]["answer_metrics"]["f1"]
        for row in rows
    }
    repeat_f1 = {
        row["question_id"]: row["conditions"]["baseline_repeatmem"]["answer_metrics"][
            "f1"
        ]
        for row in rows
    }
    differences = [repeat_f1[key] - baseline_f1[key] for key in baseline_f1]
    benchmark_names = {row["benchmark"].casefold() for row in rows}
    primary_metric = (
        "choice_accuracy"
        if benchmark_names == {"membench"}
        else "beam_rubric_score"
        if benchmark_names == {"beam"}
        else "f1"
    )
    primary_differences = []
    for row in rows:
        baseline_value = row["conditions"]["baseline"]["answer_metrics"].get(
            primary_metric
        )
        repeat_value = row["conditions"]["baseline_repeatmem"][
            "answer_metrics"
        ].get(primary_metric)
        if baseline_value is not None and repeat_value is not None:
            primary_differences.append(float(repeat_value) - float(baseline_value))
    payload = {
        "schema_version": "repeatmem.evaluation.v1",
        "created_at": utc_now(),
        "baseline": answers["baseline"],
        "dataset": str(dataset_path),
        "dataset_sha256": file_hash(dataset_path),
        "answers": str(args.answers.resolve()),
        "answers_sha256": file_hash(args.answers),
        "evaluation_implementation": str(
            args.memorydata_root.resolve() / "utils/eval_other_utils.py"
        ),
        "same_questions_answers_model_and_budget": True,
        "summary": {
            condition: summarize(rows, condition)
            for condition in ("baseline", "baseline_repeatmem")
        },
        "paired_f1": {
            "mean_repeatmem_minus_baseline": (
                statistics.fmean(differences) if differences else None
            ),
            "wins": sum(value > 1e-12 for value in differences),
            "ties": sum(abs(value) <= 1e-12 for value in differences),
            "losses": sum(value < -1e-12 for value in differences),
        },
        "paired_primary_metric": {
            "metric": primary_metric,
            "mean_repeatmem_minus_baseline": (
                statistics.fmean(primary_differences)
                if primary_differences
                else None
            ),
            "wins": sum(value > 1e-12 for value in primary_differences),
            "ties": sum(abs(value) <= 1e-12 for value in primary_differences),
            "losses": sum(value < -1e-12 for value in primary_differences),
        },
        "per_query": rows,
    }
    atomic_write_json(args.output, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


def add_model_connection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm-provider",
        choices=("openai", "vllm"),
        default="openai",
        help="OpenAI API or a vLLM OpenAI-compatible server (default: openai)",
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument(
        "--base-url",
        default=None,
        help="API base URL; vLLM endpoints normally end with /v1",
    )


def add_dataset_mapping(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--safe-corpus", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Create blind corpus and ID mapping")
    prepare.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    prepare.add_argument("--safe-corpus", type=Path, required=True)
    prepare.add_argument("--mapping", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--limit", type=int)
    prepare.add_argument("--question-ids")
    prepare.set_defaults(func=cmd_prepare)

    full_scan = commands.add_parser(
        "full-scan",
        help="LLM-score every raw memory session at query time (zero construction)",
    )
    add_dataset_mapping(full_scan)
    full_scan.add_argument("--output-root", type=Path, required=True)
    full_scan.add_argument("--model", required=True, help="LLM relevance-judge model")
    full_scan.add_argument("--top-k", type=int, default=10)
    full_scan.add_argument("--workers", type=int, default=8)
    full_scan.add_argument("--reasoning-effort", default="none")
    full_scan.add_argument("--max-completion-tokens", type=int, default=256)
    full_scan.add_argument(
        "--reuse-result", action="store_true",
        help="Reuse a compatible completed Full-Scan retrieval artifact",
    )
    full_scan.add_argument(
        "--force", action="store_true",
        help="Ignore query checkpoints and rescan every memory session",
    )
    add_model_connection(full_scan)
    full_scan.set_defaults(func=cmd_full_scan)

    build = commands.add_parser("build-index", help="Automatically build RepeatMem")
    build.add_argument("--safe-corpus", type=Path, required=True)
    build.add_argument("--artifact-root", type=Path, required=True)
    build.add_argument("--output-index", type=Path, required=True)
    build.add_argument(
        "--key-generator-model",
        "--extractor-model",
        dest="extractor_model",
        default="gpt-6-luna",
        metavar="MODEL",
        help="Model used for NER-only key generation",
    )
    build.add_argument(
        "--key-generator-reasoning-effort",
        "--extractor-reasoning-effort",
        dest="extractor_reasoning_effort",
        default="none",
        metavar="EFFORT",
    )
    build.add_argument("--max-session-chars", type=int, default=12000)
    build.add_argument("--ner-max-completion-tokens", type=int, default=512)
    build.add_argument(
        "--minimum-distinct-documents",
        type=int,
        default=1,
        help="Keep phrases seen in at least this many distinct documents",
    )
    build.add_argument("--workers", type=int, default=12)
    build.add_argument("--force", action="store_true")
    add_model_connection(build)
    build.set_defaults(func=cmd_build)

    legacy = commands.add_parser(
        "import-legacy-index", help="Convert a MemoryData-built RepeatMem index"
    )
    legacy.add_argument("--safe-corpus", type=Path, required=True)
    legacy.add_argument("--legacy-index", type=Path, required=True)
    legacy.add_argument("--legacy-opaque-corpus", type=Path, required=True)
    legacy.add_argument("--output-index", type=Path, required=True)
    legacy.set_defaults(func=cmd_import_legacy_index)

    imported = commands.add_parser(
        "import-baseline", help="Validate and import a MemoryData baseline result"
    )
    add_dataset_mapping(imported)
    imported.add_argument("--baseline", choices=BASELINES, required=True)
    imported.add_argument("--memorydata-results", type=Path, required=True)
    imported.add_argument("--top-k", type=int, default=10)
    imported.add_argument("--output", type=Path, required=True)
    imported.add_argument("--allow-query-policy-mismatch", action="store_true")
    imported.set_defaults(func=cmd_import_baseline)

    baseline = commands.add_parser(
        "run-baseline", help="Run MemoryData baseline and standardize retrieval"
    )
    add_dataset_mapping(baseline)
    baseline.add_argument("--baseline", choices=BASELINES, required=True)
    baseline.add_argument("--agent-config", type=Path, required=True)
    baseline.add_argument("--memorydata-root", type=Path, default=DEFAULT_MEMORYDATA)
    baseline.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    baseline.add_argument("--top-k", type=int, default=10)
    baseline.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Parallel processes for baseline inference (default: 12)",
    )
    baseline.add_argument(
        "--index-manifest",
        type=Path,
        help="Reuse native indexes cataloged by build_baseline_indexes.sh",
    )
    baseline.add_argument("--output-root", type=Path, required=True)
    baseline.add_argument(
        "--reuse-result",
        action="store_true",
        help="Reuse a compatible standardized retrieval.json without native execution",
    )
    baseline.add_argument("--force", action="store_true")
    baseline.set_defaults(func=cmd_run_baseline)

    augment = commands.add_parser(
        "augment", help="Run query/entity JOIN and compose both retrieval conditions"
    )
    add_dataset_mapping(augment)
    augment.add_argument("--index", type=Path, required=True)
    augment.add_argument("--baseline-retrieval", type=Path, required=True)
    augment.add_argument("--output-root", type=Path, required=True)
    augment.add_argument("--top-k", type=int)
    augment.add_argument("--selector-model", default="gpt-6-luna")
    augment.add_argument("--selector-reasoning-effort", default="none")
    augment.add_argument("--selector-max-completion-tokens", type=int, default=2000)
    augment.add_argument("--selector-validation-retries", type=int, default=1)
    augment.add_argument(
        "--rrf-kappa",
        type=float,
        default=60.0,
        help="Reciprocal-rank-fusion constant (default: 60)",
    )
    selection_source = augment.add_mutually_exclusive_group()
    selection_source.add_argument("--selection-replay", type=Path)
    selection_source.add_argument(
        "--selection-cache",
        type=Path,
        help="Read/write a provenance-validated query selection cache",
    )
    augment.add_argument(
        "--refresh-selection-cache",
        action="store_true",
        help="Ignore and replace an existing automatic selection cache",
    )
    add_model_connection(augment)
    augment.set_defaults(func=cmd_augment)

    answer = commands.add_parser("answer", help="Answer both conditions from raw sessions")
    answer.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    answer.add_argument("--retrieval", type=Path, required=True)
    answer.add_argument("--output-root", type=Path, required=True)
    answer.add_argument("--answer-model", default="gpt-6-luna")
    answer.add_argument("--answer-reasoning-effort", default="medium")
    answer.add_argument("--answer-max-completion-tokens", type=int, default=1000)
    answer.add_argument("--force", action="store_true")
    add_model_connection(answer)
    answer.set_defaults(func=cmd_answer)

    evaluate = commands.add_parser("evaluate", help="Evaluate retrieval and answers")
    evaluate.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    evaluate.add_argument("--answers", type=Path, required=True)
    evaluate.add_argument("--memorydata-root", type=Path, default=DEFAULT_MEMORYDATA)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--judge-model", default="gpt-4.1-mini")
    evaluate.add_argument("--judge-reasoning-effort", default=None)
    evaluate.add_argument("--judge-max-completion-tokens", type=int, default=512)
    add_model_connection(evaluate)
    evaluate.set_defaults(func=cmd_evaluate)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if getattr(args, "top_k", None) is not None and args.top_k <= 0:
        raise SystemExit("--top-k must be positive")
    if getattr(args, "workers", None) is not None and args.workers <= 0:
        raise SystemExit("--workers must be positive")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
