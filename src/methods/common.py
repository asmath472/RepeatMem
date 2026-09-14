"""Shared RepeatMem schemas, model protocol, serialization, and corpus mapping utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

SCHEMA_VERSION = "repeatmem.v2"


SAFE_CORPUS_VERSION = "repeatmem.safe-corpus.v1"


MAPPING_VERSION = "repeatmem.longmemeval-mapping.v1"


class ModelClient(Protocol):
    def chat_json(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, str]],
        max_completion_tokens: int,
        reasoning_effort: str | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str,
        batch_size: int,
    ) -> tuple[list[list[float]], list[dict[str, Any]]]: ...


def dedupe(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        item = str(value or "").strip()
        if item and item not in seen:
            seen.add(item)
            output.append(item)
    return output


def normalize_name(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


def stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize_vector(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    return values if norm == 0 else [value / norm for value in values]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Embedding dimensions differ: {len(left)} != {len(right)}")
    return sum(float(a) * float(b) for a, b in zip(left, right))


def render_session(session_id: str, date: str, turns: Sequence[dict[str, Any]]) -> str:
    lines = [f"Session {session_id} ({date})"]
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        text = str(turn.get("content") or "").strip()
        if text:
            lines.append(f"{str(turn.get('role') or 'unknown').title()}: {text}")
    return "\n".join(lines)


def retrieval_source_ids(
    entry: dict[str, Any], session_id: str, turn_count: int
) -> list[str]:
    """Return native retriever provenance IDs for one raw LongMemEval session."""
    segments = [
        segment
        for segment in (entry.get("session_segments") or [])
        if str(segment.get("container_session_id") or "") == session_id
    ]
    if not segments:
        return [session_id]
    segments.sort(key=lambda segment: int(segment.get("turn_start", -1)))
    source_ids: list[str] = []
    cursor = 0
    for segment in segments:
        start = segment.get("turn_start")
        end = segment.get("turn_end")
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start != cursor
            or start > end
            or end > turn_count
        ):
            raise ValueError(
                f"Invalid session segment for {entry.get('question_id')}/{session_id}: "
                f"start={start}, end={end}, cursor={cursor}, turns={turn_count}"
            )
        source_id = str(segment.get("neutral_source_id") or session_id).strip()
        if not source_id or source_id in source_ids:
            raise ValueError(
                f"Missing/duplicate retrieval source ID for "
                f"{entry.get('question_id')}/{session_id}"
            )
        source_ids.append(source_id)
        cursor = end
    if cursor != turn_count:
        raise ValueError(
            f"Session segments do not cover {entry.get('question_id')}/{session_id}: "
            f"covered={cursor}, turns={turn_count}"
        )
    return source_ids


def canonical_longmemeval_sessions(
    entry: dict[str, Any],
) -> tuple[list[tuple[Any, str, str]], list[str]]:
    """Collapse exact-content duplicate session IDs to their last occurrence."""
    corpus_id = str(entry.get("question_id") or "").strip()
    sessions = entry.get("haystack_sessions") or []
    session_ids = entry.get("haystack_session_ids") or []
    dates = entry.get("haystack_dates") or []
    if not (len(sessions) == len(session_ids) == len(dates)):
        raise ValueError(f"LongMemEval session field length mismatch: {corpus_id}")

    content_hashes: dict[str, str] = {}
    last_indices: dict[str, int] = {}
    duplicate_ids: list[str] = []
    for index, (turns, raw_id) in enumerate(zip(sessions, session_ids)):
        session_id = str(raw_id).strip()
        if not session_id:
            raise ValueError(f"Missing session ID in {corpus_id}")
        content_hash = stable_hash(turns or [])
        previous_hash = content_hashes.get(session_id)
        if previous_hash is not None:
            if previous_hash != content_hash:
                raise ValueError(
                    f"Conflicting duplicate session ID in {corpus_id}: {session_id}"
                )
            if session_id not in duplicate_ids:
                duplicate_ids.append(session_id)
        content_hashes[session_id] = content_hash
        last_indices[session_id] = index

    duplicate_set = set(duplicate_ids)
    if duplicate_set and any(
        str(segment.get("container_session_id") or "") in duplicate_set
        for segment in (entry.get("session_segments") or [])
    ):
        raise ValueError(f"Duplicate session ID has ambiguous segments in {corpus_id}")

    canonical = [
        (turns, str(raw_id).strip(), str(date))
        for index, (turns, raw_id, date) in enumerate(
            zip(sessions, session_ids, dates)
        )
        if last_indices[str(raw_id).strip()] == index
    ]
    return canonical, duplicate_ids


def prepare_longmemeval(
    entries: Sequence[dict[str, Any]], *, dataset_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split an evaluation dataset into a construction-safe corpus and an ID map."""
    corpora: dict[str, list[dict[str, Any]]] = {}
    mappings: dict[str, dict[str, Any]] = {}
    for entry in entries:
        corpus_id = str(entry.get("question_id") or "").strip()
        if not corpus_id or corpus_id in corpora:
            raise ValueError(f"Missing or duplicate question_id: {corpus_id!r}")
        canonical_sessions, duplicate_ids = canonical_longmemeval_sessions(entry)
        safe_documents: list[dict[str, Any]] = []
        mapped_documents: list[dict[str, Any]] = []
        for index, (turns, original_id, date) in enumerate(
            canonical_sessions
        ):
            opaque_id = f"S{index + 1:04d}"
            user_utterances = [
                str(turn.get("content") or "")
                for turn in (turns or [])
                if isinstance(turn, dict)
                and str(turn.get("role") or "").casefold() == "user"
            ]
            safe_document = {
                "document_id": opaque_id,
                "date": date,
                "user_utterances": user_utterances,
            }
            safe_documents.append(safe_document)
            mapped_documents.append(
                {
                    "document_id": opaque_id,
                    "original_session_id": original_id,
                    "retrieval_source_ids": retrieval_source_ids(
                        entry, original_id, len(turns or [])
                    ),
                    "index": index,
                    "date": date,
                    "construction_sha256": stable_hash(safe_document),
                    "document_text_sha256": stable_hash(
                        render_session(original_id, date, turns or [])
                    ),
                }
            )
        corpora[corpus_id] = safe_documents
        mappings[corpus_id] = {
            "documents": mapped_documents,
            "duplicate_original_session_ids_collapsed": duplicate_ids,
        }
    safe = {
        "schema_version": SAFE_CORPUS_VERSION,
        "construction_policy": {
            "allowed_document_fields": [
                "document_id",
                "date",
                "user_utterances",
            ],
            "query_answer_oracle_available": False,
            "assistant_utterances_available": False,
            "original_session_ids_available": False,
            "duplicate_session_id_policy": "exact_content_keep_last_occurrence",
        },
        "corpora": corpora,
    }
    mapping = {
        "schema_version": MAPPING_VERSION,
        "dataset_sha256": dataset_sha256,
        "safe_corpus_sha256": stable_hash(safe),
        "corpora": mappings,
    }
    validate_mapping(
        mapping,
        safe_corpus=safe,
        entries=entries,
        dataset_sha256=dataset_sha256,
    )
    return safe, mapping


def validate_safe_corpus(payload: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(payload, dict) or set(payload) != {
        "schema_version",
        "construction_policy",
        "corpora",
    }:
        raise ValueError("Safe corpus has unexpected top-level fields")
    if payload.get("schema_version") != SAFE_CORPUS_VERSION:
        raise ValueError("Unsupported safe-corpus schema")
    corpora = payload.get("corpora")
    if not isinstance(corpora, dict) or not corpora:
        raise ValueError("Safe corpus must contain non-empty corpora")
    for corpus_id, documents in corpora.items():
        if not str(corpus_id).strip() or not isinstance(documents, list):
            raise ValueError("Invalid corpus entry")
        seen: set[str] = set()
        for index, document in enumerate(documents):
            if not isinstance(document, dict) or set(document) != {
                "document_id",
                "date",
                "user_utterances",
            }:
                raise ValueError(f"Unsafe document fields: {corpus_id}/{index}")
            expected = f"S{index + 1:04d}"
            if str(document.get("document_id")) != expected or expected in seen:
                raise ValueError(f"Opaque document ordering mismatch: {corpus_id}")
            seen.add(expected)
            utterances = document.get("user_utterances")
            if not isinstance(utterances, list) or not all(
                isinstance(value, str) for value in utterances
            ):
                raise ValueError(f"Invalid user utterances: {corpus_id}/{expected}")
    return corpora


def validate_mapping(
    mapping: Any,
    *,
    safe_corpus: dict[str, Any],
    entries: Sequence[dict[str, Any]] | None = None,
    dataset_sha256: str | None = None,
) -> dict[str, dict[str, Any]]:
    if not isinstance(mapping, dict) or mapping.get("schema_version") != MAPPING_VERSION:
        raise ValueError("Unsupported mapping schema")
    if mapping.get("safe_corpus_sha256") != stable_hash(safe_corpus):
        raise ValueError("Mapping does not belong to this safe corpus")
    if dataset_sha256 and mapping.get("dataset_sha256") != dataset_sha256:
        raise ValueError("Mapping dataset hash mismatch")
    corpora = validate_safe_corpus(safe_corpus)
    mapped = mapping.get("corpora")
    if not isinstance(mapped, dict) or set(mapped) != set(corpora):
        raise ValueError("Mapping/safe-corpus IDs differ")
    for corpus_id, safe_documents in corpora.items():
        block = mapped.get(corpus_id) or {}
        rows = block.get("documents")
        duplicate_ids = block.get("duplicate_original_session_ids_collapsed", [])
        if not isinstance(rows, list) or len(rows) != len(safe_documents):
            raise ValueError(f"Mapping document count mismatch: {corpus_id}")
        if (
            not isinstance(duplicate_ids, list)
            or any(not isinstance(value, str) or not value for value in duplicate_ids)
            or len(set(duplicate_ids)) != len(duplicate_ids)
        ):
            raise ValueError(f"Invalid duplicate session metadata: {corpus_id}")
        seen_source_ids: set[str] = set()
        for index, (safe_document, row) in enumerate(zip(safe_documents, rows)):
            source_ids = row.get("retrieval_source_ids") if isinstance(row, dict) else None
            if (
                not isinstance(row, dict)
                or row.get("document_id") != safe_document["document_id"]
                or row.get("index") != index
                or row.get("date") != safe_document["date"]
                or row.get("construction_sha256") != stable_hash(safe_document)
                or not isinstance(source_ids, list)
                or not source_ids
                or any(not isinstance(value, str) or not value for value in source_ids)
                or len(set(source_ids)) != len(source_ids)
                or set(source_ids) & seen_source_ids
            ):
                raise ValueError(f"Invalid document mapping: {corpus_id}/{index}")
            seen_source_ids.update(source_ids)
    if entries is not None:
        by_id = {str(row.get("question_id")): row for row in entries}
        if set(by_id) != set(corpora):
            raise ValueError("Dataset/mapping corpus IDs differ")
        for corpus_id, block in mapped.items():
            entry = by_id[corpus_id]
            canonical_sessions, duplicate_ids = canonical_longmemeval_sessions(entry)
            rows = block["documents"]
            if len(rows) != len(canonical_sessions):
                raise ValueError(f"Dataset mapping count mismatch: {corpus_id}")
            if block.get("duplicate_original_session_ids_collapsed", []) != duplicate_ids:
                raise ValueError(f"Dataset duplicate metadata mismatch: {corpus_id}")
            for row, (turns, session_id, date) in zip(rows, canonical_sessions):
                text = render_session(session_id, date, turns or [])
                expected_source_ids = retrieval_source_ids(
                    entry, session_id, len(turns or [])
                )
                if (
                    row["original_session_id"] != session_id
                    or row["date"] != date
                    or row["document_text_sha256"] != stable_hash(text)
                    or row["retrieval_source_ids"] != expected_source_ids
                ):
                    raise ValueError(
                        f"Dataset mapping content mismatch: "
                        f"{corpus_id}/{row.get('document_id')}"
                    )
    return mapped
