#!/usr/bin/env python3

"""Run staged LongMemEval comparisons for A-Mem, Mem0, LightMem, and RepeatMem.

Prepare a construction-safe corpus, build its entity index, run or import native
baseline retrieval, augment retrieval, generate paired answers, and evaluate.
Both answer conditions use raw sessions under the same document budget.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from repeatmem import (
    BuildConfig,
    RepeatIndex,
    RepeatIndexBuilder,
    atomic_write_json,
    build_index_payload,
    compose_retrieval,
    convert_legacy_index,
    dedupe,
    file_hash,
    load_json,
    prepare_longmemeval,
    render_session,
    stable_hash,
    validate_mapping,
    validate_safe_corpus,
    validate_selected_entity_ids,
)


DEFAULT_DATASET = Path(
    "/mnt/disk1/shan/AgentMemoryBench/LongMemEval/data/longmemeval_s_cleaned.json"
)
DEFAULT_MEMORYDATA = Path("/mnt/disk1/shan/AgentMemory/MemoryData")
DEFAULT_PYTHON = Path("/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python")
BASELINES = ("a_mem", "mem0", "lightmem")
BASELINE_AGENT_MARKERS = {"a_mem": "a_mem", "mem0": "mem0", "lightmem": "lightmem"}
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
        self, *, api_key: str, base_url: str | None = None, retries: int = 3
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The openai package is required; use the MemoryData Python environment."
            ) from exc
        self.client = OpenAI(api_key=api_key, base_url=base_url)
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
            "max_completion_tokens": max_completion_tokens,
        }
        if reasoning_effort:
            request["reasoning_effort"] = reasoning_effort
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            started = time.time()
            try:
                response = self.client.chat.completions.create(**request)
                text = self._message_text(response)
                trace = {
                    "stage": stage,
                    "model": model,
                    "messages": messages,
                    "request_sha256": stable_hash(request),
                    "max_completion_tokens": max_completion_tokens,
                    "reasoning_effort": reasoning_effort,
                    "json_mode": json_mode,
                    "response": text,
                    "response_id": getattr(response, "id", None),
                    "usage": self._usage(response),
                    "latency_seconds": time.time() - started,
                    "attempt": attempt + 1,
                }
                if not text:
                    raise ValueError("Model returned an empty response")
                return text, trace
            except Exception as exc:
                last_error = exc
                if attempt < self.retries:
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
    return OpenAIClient(api_key=key, base_url=args.base_url, retries=args.retries)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    if not isinstance(payload, list):
        raise ValueError("LongMemEval dataset must be a JSON list")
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
    question = str(entry.get("question") or "").strip()
    date = str(entry.get("question_date") or "").strip()
    if date:
        return (
            f"Question date (use as the current/reference date): {date}\n"
            "Use this date when interpreting relative dates and times.\n\n"
            f"Question: {question}"
        )
    return f"Question: {question}"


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
        "question_count": len(entries),
        "session_count": sum(len(rows) for rows in safe["corpora"].values()),
        "safe_corpus": str(args.safe_corpus.resolve()),
        "safe_corpus_sha256": stable_hash(safe),
        "mapping": str(args.mapping.resolve()),
        "construction_contains_query_answer_oracle": False,
    }
    atomic_write_json(args.manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def build_config(args: argparse.Namespace) -> BuildConfig:
    return BuildConfig(
        extractor_model=args.extractor_model,
        verifier_model=args.verifier_model,
        embedding_model=args.embedding_model,
        extractor_reasoning_effort=args.extractor_reasoning_effort,
        verifier_reasoning_effort=args.verifier_reasoning_effort,
        max_session_chars=args.max_session_chars,
        extraction_items_per_call=args.extraction_items_per_call,
        extraction_call_char_budget=args.extraction_call_char_budget,
        candidate_neighbors=args.candidate_neighbors,
        candidate_cosine_threshold=args.candidate_cosine_threshold,
        verification_pairs_per_call=args.verification_pairs_per_call,
        same_entity_confidence=args.same_entity_confidence,
        clusters_per_finalization_call=args.clusters_per_finalization_call,
        max_completion_tokens=args.max_completion_tokens,
        embedding_batch_size=args.embedding_batch_size,
        workers=args.workers,
    )


def cmd_build(args: argparse.Namespace) -> int:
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
        print(
            f"[constructed] {corpus_id}: {report['entity_card_count']} cards -> "
            f"{report['entity_row_count']} entities",
            flush=True,
        )
    payload = build_index_payload(
        safe_corpus=safe, rows_by_corpus=rows_by_corpus, config=config
    )
    atomic_write_json(args.output_index, payload)
    manifest = {
        "created_at": utc_now(),
        "stage": "build_repeatmem_index",
        "safe_corpus": str(args.safe_corpus.resolve()),
        "safe_corpus_sha256": stable_hash(safe),
        "output_index": str(args.output_index.resolve()),
        "index_sha256": file_hash(args.output_index),
        "construction_contains_query_answer_oracle": False,
        "reports": reports,
    }
    atomic_write_json(args.artifact_root / "construction_manifest.json", manifest)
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
    for entry in entries:
        corpus_id = str(entry["question_id"])
        source_entry = source_dataset.get(corpus_id)
        if source_entry is None:
            raise ValueError(f"Native source dataset missing corpus: {corpus_id}")
        comparison_fields = (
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
        any(str(entry.get("question_date") or "").strip() for entry in entries)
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
    for entry in entries:
        corpus_id = str(entry["question_id"])
        if corpus_id not in source_rows:
            raise ValueError(f"Baseline result missing corpus: {corpus_id}")
        row = source_rows[corpus_id]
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
                "corpus_id": corpus_id,
                "baseline": baseline,
                "query": build_question_query(entry),
                "native_retrieval_k": native_k,
                "native_retrieved_memories": raw_memories,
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


def cmd_run_baseline(args: argparse.Namespace) -> int:
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    entries, _, _ = entries_for_mapping(
        dataset_path=args.dataset.expanduser().resolve(),
        safe_path=args.safe_corpus.expanduser().resolve(),
        mapping_path=args.mapping.expanduser().resolve(),
    )
    agent = _load_yaml(args.agent_config.expanduser().resolve())
    marker = BASELINE_AGENT_MARKERS[args.baseline]
    if marker not in str(agent.get("agent_name") or "").casefold():
        raise ValueError("Agent config does not match requested baseline")
    agent["retrieve_num"] = args.top_k
    agent["agent_variant_tag"] = f"repeatmem-{args.baseline}-k{args.top_k}"
    native_root = output_root / "native"
    agent["output_dir"] = str(native_root / "outputs" / args.baseline)
    prepared_agent = output_root / "agent_config.json"
    prepared_dataset = output_root / "dataset.json"
    dataset_config_path = output_root / "dataset_config.json"
    atomic_write_json(prepared_agent, agent)
    atomic_write_json(prepared_dataset, entries)
    dataset_config = {
        "dataset": "LongMemEval",
        "sub_dataset": f"longmemeval_repeatmem_{args.baseline}",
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
    atomic_write_json(dataset_config_path, dataset_config)
    command = [
        str(args.python.expanduser().resolve()),
        str(args.memorydata_root.expanduser().resolve() / "main.py"),
        "--agent_config",
        str(prepared_agent),
        "--dataset_config",
        str(dataset_config_path),
        "--artifact_root",
        str(native_root),
        "--fail_on_recorded_errors",
    ]
    if args.force:
        command.append("--force")
    atomic_write_json(
        output_root / "native_command.json",
        {
            "command": command,
            "cwd": str(args.memorydata_root.expanduser().resolve()),
            "secrets_in_command": False,
        },
    )
    subprocess.run(command, cwd=args.memorydata_root.expanduser().resolve(), check=True)
    candidates = list(native_root.rglob("*_results.json"))
    matching = []
    for path in candidates:
        payload = load_json(path)
        name = str(
            (payload.get("agent_config") or {}).get("agent_name") or ""
        ).casefold()
        if marker in name:
            matching.append(path)
    if len(matching) != 1:
        raise ValueError(f"Expected one native result, found: {matching}")
    standardized = standardize_baseline_results(
        baseline=args.baseline,
        source_path=matching[0],
        dataset_path=args.dataset.expanduser().resolve(),
        safe_path=args.safe_corpus.expanduser().resolve(),
        mapping_path=args.mapping.expanduser().resolve(),
        top_k=args.top_k,
    )
    output = output_root / "retrieval.json"
    atomic_write_json(output, standardized)
    print(
        json.dumps(
            {"output": str(output), "native_result": str(matching[0])}, indent=2
        )
    )
    return 0


def load_replay_selections(path: Path) -> dict[str, list[str]]:
    payload = load_json(path)
    if isinstance(payload, dict) and isinstance(payload.get("selections"), dict):
        payload = payload["selections"]
    if not isinstance(payload, dict):
        raise ValueError("Selection replay must be a corpus_id -> entity_ids object")
    result: dict[str, list[str]] = {}
    for key, value in payload.items():
        if not isinstance(value, list):
            raise ValueError(f"Selection replay value must be a list: {key}")
        result[str(key)] = dedupe(value)
    return result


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
    top_k = int(baseline.get("top_k") or 0)
    if args.top_k is not None and args.top_k != top_k:
        raise ValueError("Augmentation top_k must equal baseline top_k")
    by_corpus = {row["corpus_id"]: row for row in baseline.get("records") or []}
    if set(by_corpus) != {str(row["question_id"]) for row in entries}:
        raise ValueError("Baseline retrieval corpus IDs differ from prepared dataset")
    replay = (
        load_replay_selections(args.selection_replay)
        if args.selection_replay
        else None
    )
    if replay is not None and set(replay) != set(by_corpus):
        raise ValueError("Selection replay corpus IDs differ from baseline")
    client = None if replay is not None else require_client(args)
    output_root = args.output_root.expanduser().resolve()
    records = []
    for entry in entries:
        corpus_id = str(entry["question_id"])
        rows = index.rows(corpus_id)
        if replay is not None:
            selected = replay[corpus_id]
            validate_selected_entity_ids({"related_entity_ids": selected}, rows)
            selection_trace = {
                "stage": "repeatmem_query_entity_selection",
                "selector_called": False,
                "replayed": True,
                "selection_replay": str(args.selection_replay.resolve()),
                "selected_entity_ids": selected,
            }
        else:
            assert client is not None
            selected, selection_trace = index.select(
                corpus_id=corpus_id,
                query=build_question_query(entry),
                client=client,
                model=args.selector_model,
                reasoning_effort=args.selector_reasoning_effort,
                max_completion_tokens=args.selector_max_completion_tokens,
            )
        selection_path = output_root / "selections" / f"{corpus_id}.json"
        atomic_write_json(selection_path, selection_trace)
        opaque_to_original, order = document_maps(mapping, corpus_id)
        baseline_ranked = by_corpus[corpus_id]["baseline_ranked_document_ids"]
        baseline_ids, baseline_trace = compose_retrieval(
            rows=rows,
            selected_entity_ids=[],
            opaque_to_original=opaque_to_original,
            document_order=order,
            baseline_ranked_ids=baseline_ranked,
            top_k=top_k,
        )
        augmented_ids, augmented_trace = compose_retrieval(
            rows=rows,
            selected_entity_ids=selected,
            opaque_to_original=opaque_to_original,
            document_order=order,
            baseline_ranked_ids=baseline_ranked,
            top_k=top_k,
        )
        records.append(
            {
                "corpus_id": corpus_id,
                "baseline": baseline["baseline"],
                "query": build_question_query(entry),
                "selection_trace": str(selection_path),
                "conditions": {
                    "baseline": {
                        "document_ids": baseline_ids,
                        "retrieval": baseline_trace,
                    },
                    "baseline_repeatmem": {
                        "document_ids": augmented_ids,
                        "retrieval": augmented_trace,
                    },
                },
            }
        )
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
        "top_k": top_k,
        "selector_model": None if replay is not None else args.selector_model,
        "selection_replay": (
            str(args.selection_replay.resolve()) if replay is not None else None
        ),
        "same_final_original_document_budget": True,
        "records": records,
    }
    output_root.mkdir(parents=True, exist_ok=True)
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
    by_id = {str(row["question_id"]): row for row in dataset}
    client = require_client(args)
    output_root = args.output_root.expanduser().resolve()
    records = []
    for record in retrieval["records"]:
        corpus_id = record["corpus_id"]
        entry = by_id[corpus_id]
        results: dict[str, Any] = {}
        prompt_cache: dict[str, tuple[str, dict[str, Any]]] = {}
        for condition in ("baseline", "baseline_repeatmem"):
            document_ids = record["conditions"][condition]["document_ids"]
            messages = answer_messages(entry, document_ids)
            prompt_sha = stable_hash(messages)
            result_path = output_root / condition / corpus_id / "result.json"
            if result_path.is_file() and not args.force:
                cached = load_json(result_path)
                if (
                    cached.get("prompt_sha256") == prompt_sha
                    and cached.get("model") == args.answer_model
                    and cached.get("reasoning_effort")
                    == args.answer_reasoning_effort
                    and cached.get("max_completion_tokens")
                    == args.answer_max_completion_tokens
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
                "corpus_id": corpus_id,
                "baseline": retrieval["baseline"],
                "condition": condition,
                "model": args.answer_model,
                "reasoning_effort": args.answer_reasoning_effort,
                "max_completion_tokens": args.answer_max_completion_tokens,
                "document_ids": document_ids,
                "prompt_sha256": prompt_sha,
                "messages": messages,
                "prediction": prediction,
                "trace": trace,
                "repeatmem_entity_values_in_prompt": False,
            }
            atomic_write_json(result_path, result)
            results[condition] = result
        records.append({"corpus_id": corpus_id, "conditions": results})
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
    return {
        "oracle_session_ids": oracle,
        "retrieved_session_ids": retrieved,
        "oracle_hits": hits,
        "oracle_misses": [value for value in oracle if value not in retrieved_set],
        "oracle_recall": len(hits) / len(oracle) if oracle else None,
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


def summarize(
    rows: Sequence[dict[str, Any]], condition: str
) -> dict[str, Any]:
    subset = [row["conditions"][condition] for row in rows]
    metric_names = sorted(
        {
            name
            for row in subset
            for name in (row.get("answer_metrics") or {})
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
    summary["full_coverage_count"] = sum(
        row["retrieval_metrics"]["full_coverage"] for row in subset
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
    by_id = {str(row["question_id"]): row for row in dataset}
    calculate_metrics = _memorydata_metrics(args.memorydata_root)
    rows = []
    for answer_record in answers["records"]:
        corpus_id = answer_record["corpus_id"]
        entry = by_id[corpus_id]
        conditions = {}
        for condition in ("baseline", "baseline_repeatmem"):
            result = answer_record["conditions"][condition]
            conditions[condition] = {
                "prediction": result["prediction"],
                "document_ids": result["document_ids"],
                "retrieval_metrics": retrieval_metrics(
                    result["document_ids"], entry.get("answer_session_ids") or []
                ),
                "answer_metrics": calculate_metrics(
                    result["prediction"], entry.get("answer")
                ),
            }
        rows.append(
            {
                "corpus_id": corpus_id,
                "question_type": entry.get("question_type"),
                "conditions": conditions,
            }
        )
    baseline_f1 = {
        row["corpus_id"]: row["conditions"]["baseline"]["answer_metrics"]["f1"]
        for row in rows
    }
    repeat_f1 = {
        row["corpus_id"]: row["conditions"]["baseline_repeatmem"]["answer_metrics"][
            "f1"
        ]
        for row in rows
    }
    differences = [repeat_f1[key] - baseline_f1[key] for key in baseline_f1]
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
        "per_query": rows,
    }
    atomic_write_json(args.output, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


def add_model_connection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--retries", type=int, default=3)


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

    build = commands.add_parser("build-index", help="Automatically build RepeatMem")
    build.add_argument("--safe-corpus", type=Path, required=True)
    build.add_argument("--artifact-root", type=Path, required=True)
    build.add_argument("--output-index", type=Path, required=True)
    build.add_argument("--extractor-model", default="gpt-5-nano-2025-08-07")
    build.add_argument("--extractor-reasoning-effort", default="minimal")
    build.add_argument("--verifier-model", default="gpt-5-mini")
    build.add_argument("--verifier-reasoning-effort", default="medium")
    build.add_argument("--embedding-model", default="text-embedding-3-small")
    build.add_argument("--embedding-batch-size", type=int, default=64)
    build.add_argument("--max-session-chars", type=int, default=12000)
    build.add_argument("--extraction-items-per-call", type=int, default=4)
    build.add_argument("--extraction-call-char-budget", type=int, default=36000)
    build.add_argument("--candidate-neighbors", type=int, default=4)
    build.add_argument("--candidate-cosine-threshold", type=float, default=0.62)
    build.add_argument("--verification-pairs-per-call", type=int, default=16)
    build.add_argument("--same-entity-confidence", type=float, default=0.75)
    build.add_argument("--clusters-per-finalization-call", type=int, default=8)
    build.add_argument("--max-completion-tokens", type=int, default=5000)
    build.add_argument("--workers", type=int, default=4)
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
    baseline.add_argument("--output-root", type=Path, required=True)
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
    augment.add_argument("--selector-model", default="gpt-5-nano-2025-08-07")
    augment.add_argument("--selector-reasoning-effort", default="minimal")
    augment.add_argument("--selector-max-completion-tokens", type=int, default=2000)
    augment.add_argument("--selection-replay", type=Path)
    add_model_connection(augment)
    augment.set_defaults(func=cmd_augment)

    answer = commands.add_parser("answer", help="Answer both conditions from raw sessions")
    answer.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    answer.add_argument("--retrieval", type=Path, required=True)
    answer.add_argument("--output-root", type=Path, required=True)
    answer.add_argument("--answer-model", default="gpt-5-mini")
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
    evaluate.set_defaults(func=cmd_evaluate)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if getattr(args, "top_k", None) is not None and args.top_k <= 0:
        raise SystemExit("--top-k must be positive")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
