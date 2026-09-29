"""Construct a RepeatMem key index directly from conversational NER output.

Each session chunk uses one model call. Entity and topic phrases are normalized
and aggregated into document postings without OpenIE triple extraction.
"""

from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

from ..common import (
    SCHEMA_VERSION,
    ModelClient,
    atomic_write_json,
    dedupe,
    load_json,
    stable_hash,
    validate_safe_corpus,
)


NER_SYSTEM = """Extract concise retrieval key phrases from the user's memory passage.
Include named entities, projects, features, preferences, concerns, actions, dates, and
technical concepts that a later question may use to retrieve this passage. Treat requests
and questions as memories of what the user wanted, asked about, or was concerned about.
Every key must be a meaningful phrase copied verbatim from the supplied passage. Do not
invent, paraphrase, or copy phrases from instructions or examples.
Return only JSON: {"named_entities":["exact phrase from passage"]}"""

OPENIE_PROTOCOL = "repeatmem_conversation_ner_keys_v1"
PHRASE_NORMALIZATION = "casefold_alnum_whitespace_v1"
CONTEXT_ATTEMPTS = 3
T = TypeVar("T")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[... middle omitted by construction chunker ...]\n"
    keep = max(0, limit - len(marker))
    return text[: keep // 2] + marker + text[-(keep - keep // 2) :]


def session_chunks(document: dict[str, Any], max_chars: int) -> list[dict[str, str]]:
    """Split one session without mixing text from different document IDs."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for raw_utterance in document["user_utterances"]:
        utterance = _truncate(str(raw_utterance), max_chars)
        if current and size + len(utterance) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(utterance)
        size += len(utterance) + 2
    if current or not chunks:
        chunks.append("\n\n".join(current))
    return [
        {
            "source_id": f"{document['document_id']}#C{index + 1:02d}",
            "document_id": str(document["document_id"]),
            "date": str(document["date"]),
            "user_text": text,
        }
        for index, text in enumerate(chunks)
    ]


def ner_messages(chunk: dict[str, str]) -> list[dict[str, str]]:
    """Render the NER-only key-generation request for one chunk."""
    return [
        {"role": "system", "content": NER_SYSTEM},
        {"role": "user", "content": chunk["user_text"]},
    ]


def parse_ner_response(response: Any) -> list[str]:
    if not isinstance(response, dict) or not isinstance(
        response.get("named_entities"), list
    ):
        raise ValueError("NER response must contain named_entities[]")
    entities = response["named_entities"]
    if any(not isinstance(value, str) for value in entities):
        raise ValueError("Every named entity must be a string")
    return dedupe(entities)


def anchored_entities(
    entities: Sequence[str], passage: str
) -> tuple[list[str], list[str]]:
    """Keep only non-empty NER phrases that occur in the target passage."""
    normalized_passage = normalize_phrase(passage)
    accepted: list[str] = []
    rejected: list[str] = []
    for entity in dedupe(entities):
        normalized = normalize_phrase(entity)
        if normalized and f" {normalized} " in f" {normalized_passage} ":
            accepted.append(entity.strip())
        else:
            rejected.append(entity)
    return accepted, rejected


def normalize_phrase(value: Any) -> str:
    """Apply HippoRAG's casefold, punctuation removal, and whitespace folding."""
    text = str(value or "").casefold()
    alphanumeric = "".join(
        character if character.isalnum() or character.isspace() else " "
        for character in text
    )
    return " ".join(alphanumeric.split())


def aggregate_entity_index(
    ner_results: Sequence[dict[str, Any]], *, minimum_distinct_documents: int = 1
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate exact normalized NER phrases into document postings."""
    if minimum_distinct_documents < 1:
        raise ValueError("minimum_distinct_documents must be positive")
    occurrences: dict[str, dict[str, Any]] = {}
    for result in ner_results:
        document_id = str(result["document_id"])
        source_id = str(result["source_id"])
        date = str(result.get("date") or "")
        for surface in result.get("named_entities") or []:
            key = normalize_phrase(surface)
            if not key:
                continue
            phrase = occurrences.setdefault(
                key,
                {
                    "normalized_phrase": key,
                    "surface_forms": [],
                    "documents": {},
                },
            )
            phrase["surface_forms"].append(surface.strip())
            document = phrase["documents"].setdefault(
                document_id,
                {"surface_forms": [], "source_ids": [], "date": date},
            )
            document["surface_forms"].append(surface.strip())
            document["source_ids"].append(source_id)

    audit_rows: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    for key in sorted(occurrences):
        phrase = occurrences[key]
        counts = Counter(phrase["surface_forms"])
        canonical = sorted(
            counts, key=lambda value: (-counts[value], value.casefold(), value)
        )[0]
        aliases = sorted(
            {value for value in phrase["surface_forms"] if value != canonical},
            key=lambda value: (value.casefold(), value),
        )
        postings = []
        for document_id in sorted(phrase["documents"]):
            document = phrase["documents"][document_id]
            surfaces = Counter(document["surface_forms"])
            mention = sorted(
                surfaces, key=lambda value: (-surfaces[value], value.casefold(), value)
            )[0]
            postings.append(
                {
                    "document_id": document_id,
                    "date": document["date"],
                    "mention": mention,
                    "source_ids": sorted(set(document["source_ids"])),
                }
            )
        audit = {
            "normalized_phrase": key,
            "canonical_phrase": canonical,
            "aliases": aliases,
            "document_count": len(postings),
            "postings": postings,
            "retained": len(postings) >= minimum_distinct_documents,
        }
        audit_rows.append(audit)
        if audit["retained"]:
            index_rows.append(
                {
                    "entity_id": "",
                    "normalized_phrase": key,
                    "canonical_entity": canonical,
                    "entity_type": "ner_key",
                    "aliases": aliases,
                    "description": (
                        f"NER retrieval key observed in {len(postings)} "
                        "distinct documents."
                    ),
                    "postings": postings,
                    "facts": [],
                }
            )
    for index, row in enumerate(index_rows, 1):
        row["entity_id"] = f"R{index:04d}"
    return index_rows, audit_rows


@dataclass(frozen=True)
class BuildConfig:
    extractor_model: str
    extractor_reasoning_effort: str = "minimal"
    max_session_chars: int = 12000
    ner_max_completion_tokens: int = 512
    minimum_distinct_documents: int = 1
    workers: int = 12

    def validate(self) -> None:
        positive = (
            self.max_session_chars,
            self.ner_max_completion_tokens,
            self.minimum_distinct_documents,
            self.workers,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("All construction limits must be positive")


class RepeatIndexBuilder:
    def __init__(
        self,
        client: ModelClient,
        config: BuildConfig,
        *,
        artifact_root: str | Path,
        force: bool = False,
    ) -> None:
        config.validate()
        self.client = client
        self.config = config
        self.artifact_root = Path(artifact_root)
        self.force = force

    def _parallel(self, fn: Callable[[T], Any], values: Sequence[T]) -> list[Any]:
        if self.config.workers == 1 or len(values) < 2:
            return [fn(value) for value in values]
        with ThreadPoolExecutor(max_workers=self.config.workers) as executor:
            return list(executor.map(fn, values))

    def _validated_call(
        self,
        path: Path,
        *,
        stage: str,
        messages: list[dict[str, str]],
        max_completion_tokens: int,
        parser: Callable[[Any], T],
    ) -> tuple[T, dict[str, Any], bool, bool]:
        """Cache only schema-valid responses and retry invalid model output."""
        request_hash = stable_hash(
            {
                "protocol": OPENIE_PROTOCOL,
                "stage": stage,
                "model": self.config.extractor_model,
                "reasoning_effort": self.config.extractor_reasoning_effort,
                "max_completion_tokens": max_completion_tokens,
                "messages": messages,
            }
        )
        if path.is_file() and not self.force:
            try:
                cached = load_json(path)
                if cached.get("request_sha256") != request_hash:
                    raise ValueError("cache request hash mismatch")
                parsed = parser(cached["response"])
            except (OSError, KeyError, TypeError, ValueError):
                pass
            else:
                return parsed, cached["response"], True, bool(cached.get("skipped"))

        validation_errors: list[str] = []

        def skip_context(
            *, last_response: Any, trace: dict[str, Any]
        ) -> tuple[T, dict[str, Any], bool, bool]:
            fallback = {"named_entities": []}
            parsed = parser(fallback)
            atomic_write_json(
                path,
                {
                    "request_sha256": request_hash,
                    "response": fallback,
                    "trace": trace,
                    "validation_attempt": CONTEXT_ATTEMPTS,
                    "prior_validation_errors": validation_errors,
                    "skipped": True,
                    "skip_reason": "model_or_schema_failure",
                    "last_invalid_response": last_response,
                },
            )
            print(
                f"[skipped] {stage} context {path.stem} after "
                f"{CONTEXT_ATTEMPTS} failed attempts",
                flush=True,
            )
            return parsed, fallback, False, True

        for attempt in range(CONTEXT_ATTEMPTS):
            attempt_messages = list(messages)
            if validation_errors:
                attempt_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "The previous response failed schema validation: "
                            + validation_errors[-1]
                            + ". Return only a complete JSON object matching the requested schema."
                        ),
                    }
                )
            try:
                response, trace = self.client.chat_json(
                    stage=stage,
                    model=self.config.extractor_model,
                    messages=attempt_messages,
                    max_completion_tokens=max_completion_tokens,
                    reasoning_effort=self.config.extractor_reasoning_effort,
                )
            except Exception as exc:
                validation_errors.append(str(exc))
                return skip_context(
                    last_response=None,
                    trace={"stage": stage, "error": str(exc)},
                )
            try:
                parsed = parser(response)
            except (TypeError, ValueError) as exc:
                validation_errors.append(str(exc))
                if attempt == CONTEXT_ATTEMPTS - 1:
                    return skip_context(last_response=response, trace=trace)
                continue
            atomic_write_json(
                path,
                {
                    "request_sha256": request_hash,
                    "response": response,
                    "trace": trace,
                    "validation_attempt": attempt + 1,
                    "prior_validation_errors": validation_errors,
                },
            )
            return parsed, response, False, False
        raise AssertionError("unreachable")

    def build_corpus(
        self, corpus_id: str, documents: Sequence[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", corpus_id):
            raise ValueError(f"Unsafe corpus ID: {corpus_id!r}")
        root = self.artifact_root / corpus_id
        ner_root = root / "ner"
        ner_root.mkdir(parents=True, exist_ok=True)
        state_path = root / "document_manifest.json"
        results_path = root / "ner_results.json"
        document_by_id = {
            str(document["document_id"]): document for document in documents
        }
        if len(document_by_id) != len(documents):
            raise ValueError(f"Duplicate document IDs in corpus {corpus_id}")
        document_fingerprints = {
            document_id: stable_hash(
                {
                    "date": document.get("date"),
                    "user_utterances": document.get("user_utterances"),
                }
            )
            for document_id, document in document_by_id.items()
        }
        state_signature = stable_hash(
            {
                "protocol": OPENIE_PROTOCOL,
                "max_session_chars": self.config.max_session_chars,
            }
        )
        previous_fingerprints: dict[str, str] = {}
        previous_results: list[dict[str, Any]] = []
        if not self.force and state_path.is_file() and results_path.is_file():
            try:
                previous_state = load_json(state_path)
                if previous_state.get("state_signature") == state_signature:
                    previous_fingerprints = {
                        str(document_id): str(fingerprint)
                        for document_id, fingerprint in (
                            previous_state.get("document_fingerprints") or {}
                        ).items()
                    }
                    previous_results = list((load_json(results_path).get("chunks") or []))
            except (OSError, TypeError, ValueError):
                # A missing or incompatible state is rebuilt safely below.
                previous_fingerprints, previous_results = {}, []
        previous_by_document: dict[str, list[dict[str, Any]]] = {}
        for result in previous_results:
            document_id = str(result.get("document_id") or "")
            if document_id:
                previous_by_document.setdefault(document_id, []).append(result)
        unchanged_document_ids = {
            document_id
            for document_id, fingerprint in document_fingerprints.items()
            if previous_fingerprints.get(document_id) == fingerprint
            and document_id in previous_by_document
        }
        added_document_ids = set(document_by_id) - set(previous_fingerprints)
        deleted_document_ids = set(previous_fingerprints) - set(document_by_id)
        updated_document_ids = {
            document_id
            for document_id in set(document_by_id) & set(previous_fingerprints)
            if previous_fingerprints[document_id] != document_fingerprints[document_id]
        }
        changed_documents = [
            document
            for document_id, document in document_by_id.items()
            if document_id not in unchanged_document_ids
        ]
        chunks = [
            chunk
            for document in changed_documents
            for chunk in session_chunks(document, self.config.max_session_chars)
        ]

        def extract_ner(index_chunk: tuple[int, dict[str, str]]) -> dict[str, Any]:
            index, chunk = index_chunk
            raw_entities, response, cached, skipped = self._validated_call(
                ner_root / f"chunk_{index + 1:04d}.json",
                stage="repeatmem_ner_key_generation",
                messages=ner_messages(chunk),
                max_completion_tokens=self.config.ner_max_completion_tokens,
                parser=parse_ner_response,
            )
            entities, rejected = anchored_entities(
                raw_entities, chunk["user_text"]
            )
            return {
                "source_id": chunk["source_id"],
                "document_id": chunk["document_id"],
                "date": chunk["date"],
                "named_entities": entities,
                "rejected_unanchored_entities": rejected,
                "ner_cache_hit": cached,
                "raw_ner_response": response,
                "skipped": skipped,
                "skip_stage": "ner" if skipped else None,
            }

        ner_results = [
            result
            for document_id in unchanged_document_ids
            for result in previous_by_document[document_id]
        ]
        ner_results.extend(self._parallel(extract_ner, list(enumerate(chunks))))
        document_order = {
            document_id: index for index, document_id in enumerate(document_by_id)
        }
        ner_results.sort(
            key=lambda result: (
                document_order[str(result["document_id"])],
                str(result["source_id"]),
            )
        )
        atomic_write_json(
            results_path,
            {"protocol": OPENIE_PROTOCOL, "chunks": ner_results},
        )
        atomic_write_json(
            state_path,
            {
                "state_signature": state_signature,
                "document_fingerprints": document_fingerprints,
            },
        )
        rows, audit_rows = aggregate_entity_index(
            ner_results,
            minimum_distinct_documents=self.config.minimum_distinct_documents,
        )
        atomic_write_json(
            root / "entity_occurrences.json",
            {
                "normalization": PHRASE_NORMALIZATION,
                "minimum_distinct_documents": self.config.minimum_distinct_documents,
                "entities": audit_rows,
            },
        )
        atomic_write_json(root / "inverted_index.json", {"entities": rows})
        report = {
            "corpus_id": corpus_id,
            "key_generation_protocol": OPENIE_PROTOCOL,
            "document_count": len(documents),
            "session_chunk_count": len(ner_results),
            "processed_session_chunk_count": len(chunks),
            "named_entity_mention_count": sum(
                len(result["named_entities"]) for result in ner_results
            ),
            "rejected_unanchored_entity_count": sum(
                len(result["rejected_unanchored_entities"])
                for result in ner_results
            ),
            "normalized_entity_count": len(audit_rows),
            "entity_row_count": len(rows),
            "ner_cache_hits": sum(result["ner_cache_hit"] for result in ner_results),
            "triple_calls": 0,
            "skipped_context_count": sum(
                bool(result["skipped"]) for result in ner_results
            ),
            "skipped_contexts": [
                {
                    "source_id": result["source_id"],
                    "document_id": result["document_id"],
                    "stage": result["skip_stage"],
                }
                for result in ner_results
                if result["skipped"]
            ],
            "added_document_count": len(added_document_ids),
            "deleted_document_count": len(deleted_document_ids),
            "updated_document_count": len(updated_document_ids),
            "unchanged_document_count": len(unchanged_document_ids),
        }
        atomic_write_json(root / "build_report.json", report)
        return rows, report


def build_index_payload(
    *,
    safe_corpus: dict[str, Any],
    rows_by_corpus: dict[str, list[dict[str, Any]]],
    config: BuildConfig,
) -> dict[str, Any]:
    corpora = validate_safe_corpus(safe_corpus)
    if set(corpora) != set(rows_by_corpus):
        raise ValueError("Constructed index corpus IDs differ from safe corpus")
    return {
        "schema_version": SCHEMA_VERSION,
        "safe_corpus_sha256": stable_hash(safe_corpus),
        "construction_policy": {
            "key_generation_protocol": OPENIE_PROTOCOL,
            "pipeline": [
                "one conversational NER key-generation call per session chunk",
                "target-passage anchor validation",
                "casefold, non-alphanumeric replacement, and whitespace normalization",
                "exact normalized NER phrase to document posting aggregation",
            ],
            "phrase_normalization": PHRASE_NORMALIZATION,
            "minimum_distinct_documents": config.minimum_distinct_documents,
            "context_attempts": CONTEXT_ATTEMPTS,
            "context_failure_policy": "cache empty result and skip context",
            "triple_extraction": False,
            "semantic_entity_merging": False,
            "query_answer_oracle_input_available": False,
        },
        "models": {"key_generator": config.extractor_model},
        "corpora": {
            corpus_id: {
                "document_ids": [row["document_id"] for row in documents],
                "entities": rows_by_corpus[corpus_id],
            }
            for corpus_id, documents in corpora.items()
        },
    }
