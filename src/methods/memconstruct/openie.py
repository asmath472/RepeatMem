"""Construct a RepeatMem phrase index with HippoRAG-style OpenIE.

Each session chunk is processed independently in two live model calls: one-shot
named-entity recognition, followed by NER-conditioned triple extraction. Index
rows are produced mechanically from normalized triple subjects and objects. No
query, answer, oracle label, embedding similarity, or LLM entity merge is used.
"""

from __future__ import annotations

import json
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


NER_SYSTEM = """Your task is to extract named entities from the given paragraph.
Respond with a JSON list of entities."""

ONE_SHOT_PASSAGE = """Radio City
Radio City is India's first private FM radio station and was started on 3 July 2001.
It plays Hindi, English and regional songs.
Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features."""

ONE_SHOT_NER_RESPONSE = {
    "named_entities": [
        "Radio City",
        "India",
        "3 July 2001",
        "Hindi",
        "English",
        "May 2008",
        "PlanetRadiocity.com",
    ]
}

TRIPLE_SYSTEM = """Your task is to construct an RDF (Resource Description Framework) graph from the given passage and named entity list.
Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph.
Each triple should contain at least one, but preferably two, named entities from the list.
Clearly resolve pronouns to their specific names to maintain clarity."""

ONE_SHOT_TRIPLE_RESPONSE = {
    "triples": [
        ["Radio City", "located in", "India"],
        ["Radio City", "is", "private FM radio station"],
        ["Radio City", "started on", "3 July 2001"],
        ["Radio City", "plays songs in", "Hindi"],
        ["Radio City", "plays songs in", "English"],
        ["Radio City", "forayed into", "New Media"],
        ["Radio City", "launched", "PlanetRadiocity.com"],
        ["PlanetRadiocity.com", "launched in", "May 2008"],
        ["PlanetRadiocity.com", "offers", "news"],
        ["PlanetRadiocity.com", "offers", "videos"],
        ["PlanetRadiocity.com", "offers", "songs"],
        ["PlanetRadiocity.com", "is", "music portal"],
    ]
}

OPENIE_PROTOCOL = "hipporag_ner_conditioned_openie_v1"
PHRASE_NORMALIZATION = "casefold_alnum_whitespace_v1"
CONTEXT_ATTEMPTS = 3
HIPPORAG_REFERENCE = "HippoRAG, NeurIPS 2024, Appendix I, Figures 7 and 9"
HIPPORAG_PAPER_URL = "https://papers.neurips.cc/paper_files/paper/2024/file/6ddc001d07ca4f319af96a3024f6dbd1-Paper-Conference.pdf"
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
    """Render HippoRAG's one-shot passage NER protocol for one chunk."""
    return [
        {"role": "system", "content": NER_SYSTEM},
        {"role": "user", "content": ONE_SHOT_PASSAGE},
        {
            "role": "assistant",
            "content": json.dumps(ONE_SHOT_NER_RESPONSE, ensure_ascii=False),
        },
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


def triple_messages(
    chunk: dict[str, str], named_entities: Sequence[str]
) -> list[dict[str, str]]:
    """Render HippoRAG's one-shot NER-conditioned triple protocol."""

    def frame(passage: str, entities: Sequence[str]) -> str:
        return (
            "Convert the paragraph into a JSON dict, it has a named entity list and a triple list.\n"
            "Paragraph:\n```\n"
            + passage
            + "\n```\n\n"
            + json.dumps({"named_entities": list(entities)}, ensure_ascii=False)
        )

    return [
        {"role": "system", "content": TRIPLE_SYSTEM},
        {
            "role": "user",
            "content": frame(
                ONE_SHOT_PASSAGE, ONE_SHOT_NER_RESPONSE["named_entities"]
            ),
        },
        {
            "role": "assistant",
            "content": json.dumps(ONE_SHOT_TRIPLE_RESPONSE, ensure_ascii=False),
        },
        {"role": "user", "content": frame(chunk["user_text"], named_entities)},
    ]


def parse_triple_response(response: Any) -> list[list[str]]:
    """Validate the container and filter malformed OpenIE triples."""
    if not isinstance(response, dict) or not isinstance(response.get("triples"), list):
        raise ValueError("Triple response must contain triples[]")
    triples: list[list[str]] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in response["triples"]:
        if not isinstance(raw, list) or len(raw) != 3:
            continue
        if any(not isinstance(value, str) for value in raw):
            continue
        triple = tuple(value.strip() for value in raw)
        if not all(triple) or triple in seen:
            continue
        seen.add(triple)
        triples.append(list(triple))
    return triples


def normalize_phrase(value: Any) -> str:
    """Apply HippoRAG's casefold, punctuation removal, and whitespace folding."""
    text = str(value or "").casefold()
    alphanumeric = "".join(
        character if character.isalnum() or character.isspace() else " "
        for character in text
    )
    return " ".join(alphanumeric.split())


def aggregate_phrase_index(
    openie_results: Sequence[dict[str, Any]], *, minimum_distinct_documents: int = 2
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate exact normalized triple subjects/objects into postings."""
    if minimum_distinct_documents < 1:
        raise ValueError("minimum_distinct_documents must be positive")
    occurrences: dict[str, dict[str, Any]] = {}
    for result in openie_results:
        document_id = str(result["document_id"])
        source_id = str(result["source_id"])
        for subject, predicate, object_ in result.get("triples") or []:
            triple = [subject, predicate, object_]
            for position, surface in (("subject", subject), ("object", object_)):
                key = normalize_phrase(surface)
                if not key:
                    continue
                phrase = occurrences.setdefault(
                    key,
                    {
                        "normalized_phrase": key,
                        "surface_forms": [],
                        "documents": {},
                        "facts": [],
                    },
                )
                phrase["surface_forms"].append(surface.strip())
                document = phrase["documents"].setdefault(
                    document_id,
                    {"surface_forms": [], "source_ids": [], "triples": []},
                )
                document["surface_forms"].append(surface.strip())
                document["source_ids"].append(source_id)
                fact = {
                    "document_id": document_id,
                    "source_id": source_id,
                    "position": position,
                    "triple": triple,
                }
                if fact not in phrase["facts"]:
                    phrase["facts"].append(fact)
                if triple not in document["triples"]:
                    document["triples"].append(triple)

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
                    "mention": mention,
                    "source_ids": sorted(set(document["source_ids"])),
                    "triples": document["triples"],
                }
            )
        audit = {
            "normalized_phrase": key,
            "canonical_phrase": canonical,
            "aliases": aliases,
            "document_count": len(postings),
            "postings": postings,
            "facts": phrase["facts"],
            "retained": len(postings) >= minimum_distinct_documents,
        }
        audit_rows.append(audit)
        if audit["retained"]:
            index_rows.append(
                {
                    "entity_id": "",
                    "normalized_phrase": key,
                    "canonical_entity": canonical,
                    "entity_type": "openie_phrase",
                    "aliases": aliases,
                    "description": (
                        f"OpenIE subject/object phrase observed in {len(postings)} "
                        "distinct documents."
                    ),
                    "postings": postings,
                    "facts": phrase["facts"],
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
    triple_max_completion_tokens: int = 2048
    minimum_distinct_documents: int = 2
    workers: int = 4

    def validate(self) -> None:
        positive = (
            self.max_session_chars,
            self.ner_max_completion_tokens,
            self.triple_max_completion_tokens,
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
            fallback = (
                {"named_entities": []}
                if stage == "repeatmem_openie_ner"
                else {"triples": []}
            )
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
        ner_root = root / "openie" / "ner"
        triple_root = root / "openie" / "triples"
        ner_root.mkdir(parents=True, exist_ok=True)
        triple_root.mkdir(parents=True, exist_ok=True)
        chunks = [
            chunk
            for document in documents
            for chunk in session_chunks(document, self.config.max_session_chars)
        ]

        def extract_ner(index_chunk: tuple[int, dict[str, str]]) -> dict[str, Any]:
            index, chunk = index_chunk
            entities, response, cached, skipped = self._validated_call(
                ner_root / f"chunk_{index + 1:04d}.json",
                stage="repeatmem_openie_ner",
                messages=ner_messages(chunk),
                max_completion_tokens=self.config.ner_max_completion_tokens,
                parser=parse_ner_response,
            )
            return {
                "chunk": chunk,
                "named_entities": entities,
                "response": response,
                "cached": cached,
                "skipped": skipped,
            }

        ner_results = self._parallel(extract_ner, list(enumerate(chunks)))

        def extract_triples(index_ner: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            index, ner = index_ner
            chunk = ner["chunk"]
            if ner["skipped"]:
                return {
                    "source_id": chunk["source_id"],
                    "document_id": chunk["document_id"],
                    "date": chunk["date"],
                    "named_entities": [],
                    "triples": [],
                    "ner_cache_hit": ner["cached"],
                    "triple_cache_hit": False,
                    "raw_ner_response": ner["response"],
                    "raw_triple_response": None,
                    "skipped": True,
                    "skip_stage": "ner",
                }
            triples, response, cached, skipped = self._validated_call(
                triple_root / f"chunk_{index + 1:04d}.json",
                stage="repeatmem_openie_triples",
                messages=triple_messages(chunk, ner["named_entities"]),
                max_completion_tokens=self.config.triple_max_completion_tokens,
                parser=parse_triple_response,
            )
            return {
                "source_id": chunk["source_id"],
                "document_id": chunk["document_id"],
                "date": chunk["date"],
                "named_entities": ner["named_entities"],
                "triples": triples,
                "ner_cache_hit": ner["cached"],
                "triple_cache_hit": cached,
                "raw_ner_response": ner["response"],
                "raw_triple_response": response,
                "skipped": skipped,
                "skip_stage": "triples" if skipped else None,
            }

        openie_results = self._parallel(extract_triples, list(enumerate(ner_results)))
        atomic_write_json(
            root / "openie_results.json",
            {"protocol": OPENIE_PROTOCOL, "chunks": openie_results},
        )
        rows, audit_rows = aggregate_phrase_index(
            openie_results,
            minimum_distinct_documents=self.config.minimum_distinct_documents,
        )
        atomic_write_json(
            root / "phrase_occurrences.json",
            {
                "normalization": PHRASE_NORMALIZATION,
                "minimum_distinct_documents": self.config.minimum_distinct_documents,
                "phrases": audit_rows,
            },
        )
        atomic_write_json(root / "inverted_index.json", {"entities": rows})
        report = {
            "corpus_id": corpus_id,
            "document_count": len(documents),
            "session_chunk_count": len(chunks),
            "named_entity_mention_count": sum(
                len(result["named_entities"]) for result in openie_results
            ),
            "triple_count": sum(len(result["triples"]) for result in openie_results),
            "normalized_phrase_count": len(audit_rows),
            "entity_row_count": len(rows),
            "ner_cache_hits": sum(result["ner_cache_hit"] for result in openie_results),
            "triple_cache_hits": sum(
                result["triple_cache_hit"] for result in openie_results
            ),
            "skipped_context_count": sum(
                bool(result["skipped"]) for result in openie_results
            ),
            "skipped_contexts": [
                {
                    "source_id": result["source_id"],
                    "document_id": result["document_id"],
                    "stage": result["skip_stage"],
                }
                for result in openie_results
                if result["skipped"]
            ],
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
            "openie_protocol": OPENIE_PROTOCOL,
            "openie_reference": HIPPORAG_REFERENCE,
            "openie_reference_url": HIPPORAG_PAPER_URL,
            "pipeline": [
                "one-shot named-entity recognition per session chunk",
                "one-shot NER-conditioned OpenIE triple extraction per session chunk",
                "triple subject/object phrase extraction",
                "casefold, non-alphanumeric replacement, and whitespace normalization",
                "exact normalized phrase to document posting aggregation",
            ],
            "phrase_normalization": PHRASE_NORMALIZATION,
            "minimum_distinct_documents": config.minimum_distinct_documents,
            "context_attempts": CONTEXT_ATTEMPTS,
            "context_failure_policy": "cache empty result and skip context",
            "semantic_entity_merging": False,
            "query_answer_oracle_input_available": False,
        },
        "models": {"openie": config.extractor_model},
        "corpora": {
            corpus_id: {
                "document_ids": [row["document_id"] for row in documents],
                "entities": rows_by_corpus[corpus_id],
            }
            for corpus_id, documents in corpora.items()
        },
    }
