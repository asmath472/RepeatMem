"""Build RepeatMem entity-to-document indexes from construction-safe sessions.

Extract session-local cards, generate candidate pairs, verify entity identity,
finalize clusters, and persist index artifacts. Queries are not construction inputs."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from ..common import (
    SCHEMA_VERSION,
    ModelClient,
    dedupe,
    normalize_name,
    stable_hash,
    atomic_write_json,
    load_json,
    normalize_vector,
    cosine_similarity,
    validate_safe_corpus,
)

EXTRACTION_SYSTEM = """You extract compact entity cards from independent conversation sessions.
Use only the supplied user utterances. Extract named people, organizations, places, products,
user-owned objects, ongoing projects, relationships, education or career history, and stable
recurring activities that could plausibly recur in another session. Never merge or compare
different session IDs in this stage. Exclude the generic user, assistant, broad topics, and
generic unnamed roles. Preserve identity-bearing details. Return valid JSON only."""


VERIFICATION_SYSTEM = """You verify whether two compact cards refer to the same specific entity
or the same stable user-centered recurring activity. Exact name overlap is not sufficient when
roles, ownership, or object identity differ. Different surface forms may match when identity
evidence is strong. Broad topical similarity is not a match. Return valid JSON only."""


FINALIZATION_SYSTEM = """You convert verified cross-session entity clusters into conservative
RepeatMem rows. Include only clusters representing one stable entity or one narrowly defined
user-centered recurring activity across at least two sessions. Exclude broad topic clusters,
ambiguous same-name people, and unrelated objects sharing only a brand. Use only supplied cards.
Return valid JSON only."""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[... middle omitted by construction chunker ...]\n"
    keep = max(0, limit - len(marker))
    return text[: keep // 2] + marker + text[-(keep - keep // 2) :]


def session_chunks(document: dict[str, Any], max_chars: int) -> list[dict[str, str]]:
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for utterance in document["user_utterances"]:
        utterance = _truncate(utterance, max_chars)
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
            "document_id": document["document_id"],
            "date": document["date"],
            "user_text": text,
        }
        for index, text in enumerate(chunks)
    ]


def make_batches(
    items: Sequence[dict[str, Any]], max_items: int, max_chars: int, text_key: str
) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for item in items:
        item_size = len(str(item.get(text_key) or ""))
        if current and (len(current) >= max_items or size + item_size > max_chars):
            batches.append(current)
            current, size = [], 0
        current.append(item)
        size += item_size
    if current:
        batches.append(current)
    return batches


def extraction_messages(batch: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    inputs = [
        {
            "source_id": row["source_id"],
            "document_id": row["document_id"],
            "date": row["date"],
            "user_utterances": row["user_text"],
        }
        for row in batch
    ]
    prompt = f"""Extract entity cards independently for each supplied session chunk.

Rules:
- Never merge or compare different document IDs in this stage.
- Keep identity-bearing names, aliases, roles, ownership, relationships, project names,
  recurring schedules, and concrete user activities.
- Evidence is a short exact excerpt or faithful compact paraphrase of the user text.
- Return at most 15 cards per input chunk and one sessions row for every input source_id.

Input session chunks:
{json.dumps(inputs, ensure_ascii=False)}

Return JSON:
{{"sessions":[{{"source_id":"S0001#C01","document_id":"S0001","entities":[
{{"mention":"Luna","canonical_hint":"Luna, the user's cat","entity_type":"pet",
"relation_to_user":"the user's cat","aliases":["my cat"],"attributes":{{"species":"cat"}},
"evidence":"My cat Luna..."}}]}}]}}"""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM},
        {"role": "user", "content": prompt},
    ]


def parse_extraction_response(
    response: Any, batch: Sequence[dict[str, str]]
) -> list[dict[str, Any]]:
    if not isinstance(response, dict) or not isinstance(response.get("sessions"), list):
        raise ValueError("Extraction response must contain sessions[]")
    allowed = {row["source_id"]: row["document_id"] for row in batch}
    seen: set[str] = set()
    cards: list[dict[str, Any]] = []
    for result in response["sessions"]:
        if not isinstance(result, dict):
            raise ValueError("Extraction session row must be an object")
        source_id = str(result.get("source_id") or "")
        document_id = str(result.get("document_id") or "")
        if source_id not in allowed or allowed[source_id] != document_id or source_id in seen:
            raise ValueError(f"Invalid extraction source: {source_id}")
        seen.add(source_id)
        entities = result.get("entities")
        if not isinstance(entities, list):
            raise ValueError(f"entities must be a list: {source_id}")
        for entity in entities:
            if not isinstance(entity, dict):
                raise ValueError("Entity card must be an object")
            mention = str(entity.get("mention") or "").strip()
            canonical = str(entity.get("canonical_hint") or mention).strip()
            entity_type = str(entity.get("entity_type") or "").strip()
            evidence = str(entity.get("evidence") or "").strip()
            if not all((mention, canonical, entity_type, evidence)):
                raise ValueError(f"Incomplete entity card: {source_id}")
            aliases = entity.get("aliases") or []
            attributes = entity.get("attributes") or {}
            if not isinstance(aliases, list) or not isinstance(attributes, dict):
                raise ValueError(f"Invalid aliases/attributes: {source_id}")
            cards.append(
                {
                    "document_id": document_id,
                    "source_id": source_id,
                    "mention": mention,
                    "canonical_hint": canonical,
                    "entity_type": entity_type,
                    "relation_to_user": str(entity.get("relation_to_user") or "").strip(),
                    "aliases": dedupe(aliases)[:10],
                    "attributes": {
                        str(key): str(value)
                        for key, value in list(attributes.items())[:12]
                        if str(key).strip() and str(value).strip()
                    },
                    "evidence": evidence,
                }
            )
    if seen != set(allowed):
        raise ValueError(f"Extraction omitted sources: {sorted(set(allowed) - seen)}")
    return cards


def deduplicate_cards(cards: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for card in cards:
        key = (
            str(card["document_id"]),
            normalize_name(card["canonical_hint"]),
            normalize_name(card["entity_type"]),
        )
        existing = unique.get(key)
        if key[1] and (existing is None or len(card["evidence"]) > len(existing["evidence"])):
            unique[key] = dict(card)
    output = sorted(
        unique.values(),
        key=lambda row: (
            row["document_id"],
            normalize_name(row["canonical_hint"]),
            normalize_name(row["entity_type"]),
        ),
    )
    for index, card in enumerate(output, 1):
        card["card_id"] = f"E{index:05d}"
    return output


def card_text(card: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"name: {card['canonical_hint']}",
            f"mention: {card['mention']}",
            f"type: {card['entity_type']}",
            f"relation: {card['relation_to_user']}",
            f"aliases: {', '.join(card['aliases'])}",
            "attributes: " + json.dumps(card["attributes"], ensure_ascii=False, sort_keys=True),
            f"evidence: {card['evidence']}",
        ]
    )


def candidate_pairs(
    cards: Sequence[dict[str, Any]],
    vectors: Sequence[Sequence[float]],
    *,
    neighbors: int,
    threshold: float,
) -> list[dict[str, Any]]:
    if len(cards) != len(vectors):
        raise ValueError("Card/vector count mismatch")
    pairs: dict[tuple[int, int], float] = {}
    for left, card in enumerate(cards):
        scored: list[tuple[float, int]] = []
        left_name = normalize_name(card["canonical_hint"])
        left_aliases = {
            normalize_name(value)
            for value in [card["mention"], *card.get("aliases", [])]
            if normalize_name(value)
        }
        for right, other in enumerate(cards):
            if right <= left or card["document_id"] == other["document_id"]:
                continue
            score = cosine_similarity(vectors[left], vectors[right])
            right_name = normalize_name(other["canonical_hint"])
            right_aliases = {
                normalize_name(value)
                for value in [other["mention"], *other.get("aliases", [])]
                if normalize_name(value)
            }
            exact = bool(
                left_name
                and (
                    left_name == right_name
                    or left_name in right_aliases
                    or right_name in left_aliases
                    or left_aliases & right_aliases
                )
            )
            if exact or score >= threshold:
                scored.append((score, right))
        scored.sort(key=lambda row: (-row[0], row[1]))
        for score, right in scored[:neighbors]:
            pairs[(left, right)] = max(score, pairs.get((left, right), -1.0))
    return [
        {
            "pair_id": f"P{index + 1:05d}",
            "left_index": left,
            "right_index": right,
            "left_card_id": cards[left]["card_id"],
            "right_card_id": cards[right]["card_id"],
            "embedding_cosine": score,
        }
        for index, ((left, right), score) in enumerate(sorted(pairs.items()))
    ]


def verification_messages(
    pairs: Sequence[dict[str, Any]], cards: Sequence[dict[str, Any]]
) -> list[dict[str, str]]:
    rows = [
        {
            "pair_id": pair["pair_id"],
            "embedding_cosine": round(float(pair["embedding_cosine"]), 6),
            "left": cards[pair["left_index"]],
            "right": cards[pair["right_index"]],
        }
        for pair in pairs
    ]
    prompt = f"""Verify every candidate pair independently.
Accept only the same specific entity or the same narrowly defined user-centered recurring
activity. Reject ambiguous same-name roles, different same-brand objects, broad topics, and
independent events in the same domain.

Candidate pairs:
{json.dumps(rows, ensure_ascii=False)}

Return one row per pair:
{{"pairs":[{{"pair_id":"P00001","same_entity":true,"confidence":0.95,
"canonical_entity":"Luna, the user's cat","reason":"identity evidence"}}]}}"""
    return [
        {"role": "system", "content": VERIFICATION_SYSTEM},
        {"role": "user", "content": prompt},
    ]


def parse_verification_response(
    response: Any,
    pairs: Sequence[dict[str, Any]],
    confidence_threshold: float,
) -> list[dict[str, Any]]:
    if not isinstance(response, dict) or not isinstance(response.get("pairs"), list):
        raise ValueError("Verification response must contain pairs[]")
    valid = {pair["pair_id"] for pair in pairs}
    results: dict[str, dict[str, Any]] = {}
    for row in response["pairs"]:
        if not isinstance(row, dict):
            raise ValueError("Verification row must be an object")
        pair_id = str(row.get("pair_id") or "")
        if pair_id not in valid or pair_id in results:
            raise ValueError(f"Invalid verification pair ID: {pair_id}")
        if not isinstance(row.get("same_entity"), bool):
            raise ValueError(f"same_entity must be boolean: {pair_id}")
        try:
            confidence = float(row.get("confidence"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid confidence: {pair_id}") from exc
        results[pair_id] = {
            "pair_id": pair_id,
            "same_entity": row["same_entity"],
            "confidence": confidence,
            "canonical_entity": str(row.get("canonical_entity") or "").strip(),
            "reason": str(row.get("reason") or "").strip(),
            "accepted": bool(row["same_entity"] and confidence >= confidence_threshold),
        }
    if set(results) != valid:
        raise ValueError(f"Verification omitted pairs: {sorted(valid - set(results))}")
    return [results[pair["pair_id"]] for pair in pairs]


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def verified_clusters(
    cards: Sequence[dict[str, Any]],
    pairs: Sequence[dict[str, Any]],
    accepted_pair_ids: set[str],
) -> list[list[dict[str, Any]]]:
    union = UnionFind(len(cards))
    for pair in pairs:
        if pair["pair_id"] in accepted_pair_ids:
            union.union(pair["left_index"], pair["right_index"])
    groups: dict[int, list[dict[str, Any]]] = {}
    for index, card in enumerate(cards):
        groups.setdefault(union.find(index), []).append(dict(card))
    clusters = [
        sorted(group, key=lambda row: (row["document_id"], row["card_id"]))
        for group in groups.values()
        if len({row["document_id"] for row in group}) >= 2
    ]
    return sorted(clusters, key=lambda rows: (rows[0]["document_id"], rows[0]["card_id"]))


def finalization_messages(clusters: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    prompt = f"""Finalize every verified cluster conservatively.
- Include only one stable entity or narrowly defined recurring activity supported in at least
  two distinct documents.
- Do not introduce facts absent from cards.
- Occurrences must use document_id values from their cluster.
- Return include=false for broad, ambiguous, or accidentally chained clusters.

Verified clusters:
{json.dumps(list(clusters), ensure_ascii=False)}

Return one row per cluster:
{{"clusters":[{{"cluster_id":"C0001","include":true,
"canonical_entity":"Luna, the user's cat","entity_type":"pet","aliases":["Luna","my cat"],
"description":"The same pet appears across sessions.","occurrences":[
{{"document_id":"S0001","mention":"Luna's health"}},
{{"document_id":"S0003","mention":"Luna's diet"}}]}}]}}"""
    return [
        {"role": "system", "content": FINALIZATION_SYSTEM},
        {"role": "user", "content": prompt},
    ]


def parse_finalization_response(
    response: Any, cluster_lookup: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    if not isinstance(response, dict) or not isinstance(response.get("clusters"), list):
        raise ValueError("Finalization response must contain clusters[]")
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for result in response["clusters"]:
        if not isinstance(result, dict):
            raise ValueError("Finalization row must be an object")
        cluster_id = str(result.get("cluster_id") or "")
        if cluster_id not in cluster_lookup or cluster_id in seen:
            raise ValueError(f"Invalid finalization cluster ID: {cluster_id}")
        seen.add(cluster_id)
        if not isinstance(result.get("include"), bool):
            raise ValueError(f"include must be boolean: {cluster_id}")
        if not result["include"]:
            continue
        cards = cluster_lookup[cluster_id]
        valid_documents = {str(card["document_id"]) for card in cards}
        occurrences: list[dict[str, str]] = []
        used: set[str] = set()
        for occurrence in result.get("occurrences") or []:
            if not isinstance(occurrence, dict):
                continue
            document_id = str(occurrence.get("document_id") or "")
            mention = str(occurrence.get("mention") or "").strip()
            if document_id in valid_documents and document_id not in used and mention:
                used.add(document_id)
                occurrences.append({"document_id": document_id, "mention": mention})
        if len(occurrences) < 2:
            raise ValueError(f"Included cluster has fewer than two documents: {cluster_id}")
        canonical = str(result.get("canonical_entity") or "").strip()
        entity_type = str(result.get("entity_type") or "").strip()
        description = str(result.get("description") or "").strip()
        if not all((canonical, entity_type, description)):
            raise ValueError(f"Incomplete final entity: {cluster_id}")
        rows.append(
            {
                "_cluster_id": cluster_id,
                "canonical_entity": canonical,
                "entity_type": entity_type,
                "aliases": dedupe(result.get("aliases") or [])[:12],
                "description": description,
                "postings": sorted(occurrences, key=lambda row: row["document_id"]),
            }
        )
    if seen != set(cluster_lookup):
        raise ValueError(f"Finalization omitted clusters: {sorted(set(cluster_lookup) - seen)}")
    return rows


@dataclass(frozen=True)
class BuildConfig:
    extractor_model: str
    verifier_model: str
    embedding_model: str
    extractor_reasoning_effort: str = "minimal"
    verifier_reasoning_effort: str = "medium"
    max_session_chars: int = 12000
    extraction_items_per_call: int = 4
    extraction_call_char_budget: int = 36000
    candidate_neighbors: int = 4
    candidate_cosine_threshold: float = 0.62
    verification_pairs_per_call: int = 16
    same_entity_confidence: float = 0.75
    clusters_per_finalization_call: int = 8
    max_completion_tokens: int = 5000
    embedding_batch_size: int = 64
    workers: int = 4

    def validate(self) -> None:
        positive = (
            self.max_session_chars,
            self.extraction_items_per_call,
            self.extraction_call_char_budget,
            self.candidate_neighbors,
            self.verification_pairs_per_call,
            self.clusters_per_finalization_call,
            self.max_completion_tokens,
            self.embedding_batch_size,
            self.workers,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("All construction batch/budget values must be positive")
        if not 0 <= self.candidate_cosine_threshold <= 1:
            raise ValueError("candidate_cosine_threshold must be in [0,1]")
        if not 0 <= self.same_entity_confidence <= 1:
            raise ValueError("same_entity_confidence must be in [0,1]")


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

    def _parallel(self, fn: Callable[[Any], Any], values: Sequence[Any]) -> list[Any]:
        if self.config.workers == 1 or len(values) < 2:
            return [fn(value) for value in values]
        with ThreadPoolExecutor(max_workers=self.config.workers) as executor:
            return list(executor.map(fn, values))

    def _cached_call(
        self,
        path: Path,
        *,
        stage: str,
        model: str,
        reasoning_effort: str,
        messages: list[dict[str, str]],
    ) -> tuple[dict[str, Any], bool]:
        request_hash = stable_hash(
            {
                "stage": stage,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "max_completion_tokens": self.config.max_completion_tokens,
                "messages": messages,
            }
        )
        if path.is_file() and not self.force:
            cached = load_json(path)
            if cached.get("request_sha256") == request_hash:
                return cached["response"], True
        response, trace = self.client.chat_json(
            stage=stage,
            model=model,
            messages=messages,
            max_completion_tokens=self.config.max_completion_tokens,
            reasoning_effort=reasoning_effort,
        )
        atomic_write_json(
            path,
            {
                "request_sha256": request_hash,
                "response": response,
                "trace": trace,
            },
        )
        return response, False

    def build_corpus(
        self, corpus_id: str, documents: Sequence[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", corpus_id):
            raise ValueError(f"Unsafe corpus ID: {corpus_id!r}")
        root = self.artifact_root / corpus_id
        extraction_root = root / "extraction_batches"
        verification_root = root / "verification_batches"
        finalization_root = root / "finalization_batches"
        for path in (extraction_root, verification_root, finalization_root):
            path.mkdir(parents=True, exist_ok=True)
        chunks = [
            chunk
            for document in documents
            for chunk in session_chunks(document, self.config.max_session_chars)
        ]
        extraction_batches = make_batches(
            chunks,
            self.config.extraction_items_per_call,
            self.config.extraction_call_char_budget,
            "user_text",
        )

        def extract(index_batch: tuple[int, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], bool]:
            index, batch = index_batch
            response, cached = self._cached_call(
                extraction_root / f"batch_{index + 1:04d}.json",
                stage="repeatmem_session_local_extraction",
                model=self.config.extractor_model,
                reasoning_effort=self.config.extractor_reasoning_effort,
                messages=extraction_messages(batch),
            )
            return parse_extraction_response(response, batch), cached

        extraction_results = self._parallel(extract, list(enumerate(extraction_batches)))
        cards = deduplicate_cards(
            card for batch_cards, _ in extraction_results for card in batch_cards
        )
        atomic_write_json(root / "entity_cards.json", {"cards": cards})

        card_texts = [card_text(card) for card in cards]
        embedding_path = root / "entity_embeddings.json"
        embedding_hash = stable_hash(
            {"model": self.config.embedding_model, "texts": card_texts}
        )
        embedding_cached = False
        vectors: list[list[float]] = []
        if embedding_path.is_file() and not self.force:
            cached = load_json(embedding_path)
            if cached.get("input_sha256") == embedding_hash:
                vectors = cached.get("vectors") or []
                embedding_cached = len(vectors) == len(cards)
        if cards and not embedding_cached:
            vectors, traces = self.client.embed(
                card_texts,
                model=self.config.embedding_model,
                batch_size=self.config.embedding_batch_size,
            )
            vectors = [normalize_vector(vector) for vector in vectors]
            atomic_write_json(
                embedding_path,
                {
                    "input_sha256": embedding_hash,
                    "embedding_model": self.config.embedding_model,
                    "vectors": vectors,
                    "traces": traces,
                },
            )
        pairs = candidate_pairs(
            cards,
            vectors,
            neighbors=self.config.candidate_neighbors,
            threshold=self.config.candidate_cosine_threshold,
        )
        atomic_write_json(root / "candidate_pairs.json", {"pairs": pairs})
        pair_batches = [
            pairs[start : start + self.config.verification_pairs_per_call]
            for start in range(0, len(pairs), self.config.verification_pairs_per_call)
        ]

        def verify(index_batch: tuple[int, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], bool]:
            index, batch = index_batch
            response, cached = self._cached_call(
                verification_root / f"batch_{index + 1:04d}.json",
                stage="repeatmem_pairwise_identity_verification",
                model=self.config.verifier_model,
                reasoning_effort=self.config.verifier_reasoning_effort,
                messages=verification_messages(batch, cards),
            )
            return (
                parse_verification_response(
                    response, batch, self.config.same_entity_confidence
                ),
                cached,
            )

        verification_results = self._parallel(verify, list(enumerate(pair_batches)))
        decisions = [
            decision for batch_decisions, _ in verification_results for decision in batch_decisions
        ]
        decision_by_id = {row["pair_id"]: row for row in decisions}
        decision_rows = [
            {**pair, **decision_by_id[pair["pair_id"]]} for pair in pairs
        ]
        atomic_write_json(root / "identity_decisions.json", {"pairs": decision_rows})
        accepted = {row["pair_id"] for row in decisions if row["accepted"]}
        clusters = verified_clusters(cards, pairs, accepted)
        cluster_records = [
            {"cluster_id": f"C{index + 1:04d}", "cards": cluster}
            for index, cluster in enumerate(clusters)
        ]
        atomic_write_json(
            root / "verified_clusters.json",
            {"accepted_pair_ids": sorted(accepted), "clusters": cluster_records},
        )
        cluster_batches = [
            cluster_records[start : start + self.config.clusters_per_finalization_call]
            for start in range(0, len(cluster_records), self.config.clusters_per_finalization_call)
        ]

        def finalize(index_batch: tuple[int, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], bool]:
            index, batch = index_batch
            response, cached = self._cached_call(
                finalization_root / f"batch_{index + 1:04d}.json",
                stage="repeatmem_cluster_finalization",
                model=self.config.verifier_model,
                reasoning_effort=self.config.verifier_reasoning_effort,
                messages=finalization_messages(batch),
            )
            lookup = {row["cluster_id"]: row["cards"] for row in batch}
            return parse_finalization_response(response, lookup), cached

        finalization_results = self._parallel(finalize, list(enumerate(cluster_batches)))
        rows = [row for batch_rows, _ in finalization_results for row in batch_rows]
        rows.sort(
            key=lambda row: (
                row["postings"][0]["document_id"],
                normalize_name(row["canonical_entity"]),
            )
        )
        for index, row in enumerate(rows, 1):
            row.pop("_cluster_id", None)
            row["entity_id"] = f"R{index:04d}"
        atomic_write_json(root / "inverted_index.json", {"entities": rows})
        report = {
            "corpus_id": corpus_id,
            "document_count": len(documents),
            "session_chunk_count": len(chunks),
            "entity_card_count": len(cards),
            "candidate_pair_count": len(pairs),
            "accepted_pair_count": len(accepted),
            "verified_cluster_count": len(clusters),
            "entity_row_count": len(rows),
            "extraction_cache_hits": sum(cached for _, cached in extraction_results),
            "verification_cache_hits": sum(cached for _, cached in verification_results),
            "finalization_cache_hits": sum(cached for _, cached in finalization_results),
            "embedding_cache_hit": embedding_cached,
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
            "pipeline": [
                "session-local OpenIE extraction",
                "name/alias and embedding candidate generation",
                "LLM pairwise identity verification",
                "connected-component clustering",
                "LLM conservative cluster finalization",
            ],
            "minimum_distinct_documents": 2,
            "query_answer_oracle_input_available": False,
            "candidate_neighbors": config.candidate_neighbors,
            "candidate_cosine_threshold": config.candidate_cosine_threshold,
            "same_entity_confidence": config.same_entity_confidence,
        },
        "models": {
            "extractor": config.extractor_model,
            "verifier_and_finalizer": config.verifier_model,
            "embedding": config.embedding_model,
        },
        "corpora": {
            corpus_id: {
                "document_ids": [row["document_id"] for row in documents],
                "entities": rows_by_corpus[corpus_id],
            }
            for corpus_id, documents in corpora.items()
        },
    }


def validate_legacy_opaque_corpus(
    legacy_opaque: Any, safe_corpus: dict[str, Any]
) -> None:
    """Prove that a MemoryData blind corpus contains the same construction text."""
    corpora = validate_safe_corpus(safe_corpus)
    if not isinstance(legacy_opaque, dict):
        raise ValueError("Legacy opaque corpus must be an object")
    memories = legacy_opaque.get("memories")
    if not isinstance(memories, dict) or set(memories) != set(corpora):
        raise ValueError("Legacy opaque/safe-corpus IDs differ")
    for corpus_id, safe_documents in corpora.items():
        legacy_documents = memories[corpus_id]
        if not isinstance(legacy_documents, list) or len(legacy_documents) != len(
            safe_documents
        ):
            raise ValueError(f"Legacy opaque document count mismatch: {corpus_id}")
        for index, (legacy_document, safe_document) in enumerate(
            zip(legacy_documents, safe_documents)
        ):
            normalized = {
                "document_id": str(legacy_document.get("session_id") or ""),
                "date": str(legacy_document.get("date") or ""),
                "user_utterances": legacy_document.get("user_utterances"),
            }
            if normalized != safe_document:
                raise ValueError(
                    f"Legacy opaque content mismatch: {corpus_id}/{index}"
                )


def convert_legacy_index(
    legacy: dict[str, Any],
    safe_corpus: dict[str, Any],
    *,
    legacy_opaque: dict[str, Any],
) -> dict[str, Any]:
    """Convert MemoryData's built repetitive-memory rows for artifact replay."""
    corpora = validate_safe_corpus(safe_corpus)
    validate_legacy_opaque_corpus(legacy_opaque, safe_corpus)
    legacy_questions = legacy.get("questions")
    if not isinstance(legacy_questions, dict) or set(legacy_questions) != set(corpora):
        raise ValueError("Legacy index/safe-corpus IDs differ")
    converted: dict[str, Any] = {}
    for corpus_id, documents in corpora.items():
        valid_documents = {row["document_id"] for row in documents}
        entities = []
        for row in legacy_questions[corpus_id]:
            postings = [
                {
                    "document_id": str(item.get("session_id") or ""),
                    "mention": str(item.get("mention") or "").strip(),
                }
                for item in row.get("occurrences") or []
            ]
            if len({item["document_id"] for item in postings}) < 2:
                raise ValueError(f"Legacy entity has fewer than two documents: {corpus_id}")
            if {item["document_id"] for item in postings} - valid_documents:
                raise ValueError(f"Legacy postings do not match opaque corpus: {corpus_id}")
            entities.append(
                {
                    "entity_id": str(row.get("memory_id") or ""),
                    "canonical_entity": str(row.get("canonical_entity") or ""),
                    "entity_type": str(row.get("entity_type") or ""),
                    "aliases": dedupe(row.get("aliases") or []),
                    "description": str(row.get("description") or ""),
                    "postings": postings,
                }
            )
        converted[corpus_id] = {
            "document_ids": [row["document_id"] for row in documents],
            "entities": entities,
        }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "safe_corpus_sha256": stable_hash(safe_corpus),
        "construction_policy": {
            "pipeline": (legacy.get("construction_policy") or {}).get("pipeline", []),
            "minimum_distinct_documents": 2,
            "query_answer_oracle_input_available": False,
            "imported_from_memorydata_legacy_index": True,
        },
        "models": legacy.get("builder_models") or {},
        "corpora": converted,
    }
    # Validate imported artifacts with the same reader used during inference.
    from ..meminference import RepeatIndex

    RepeatIndex(payload)
    return payload
