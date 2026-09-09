"""Retrieve documents through RepeatMem indexes and merge native baseline results.

Load the index, select entities for a query, expand their postings, and fill the
remaining document budget from baseline top-k results before chronological sorting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from ..common import (
    SCHEMA_VERSION,
    ModelClient,
    dedupe,
    load_json,
)

SELECTION_SYSTEM = """You select RepeatMem OpenIE phrase rows for a query. Select a row only when
the phrase, an alias, or one of its extracted facts is directly needed to answer the query.
Broad topical similarity is insufficient. Use only supplied row IDs and return valid JSON."""


def selection_messages(rows: Sequence[dict[str, Any]], query: str) -> list[dict[str, str]]:
    compact = [
        {
            "entity_id": row["entity_id"],
            "canonical_entity": row["canonical_entity"],
            "entity_type": row["entity_type"],
            "aliases": row.get("aliases") or [],
            "description": row["description"],
            "openie_facts": [
                fact["triple"]
                for fact in (row.get("facts") or [])[:20]
                if isinstance(fact, dict) and isinstance(fact.get("triple"), list)
            ],
            "occurrence_mentions": [
                occurrence["mention"] for occurrence in row.get("postings") or []
            ],
        }
        for row in rows
    ]
    prompt = f"""Select every RepeatMem row directly relevant to the query.
- Require a matching phrase, alias, explicit coreference, or directly relevant OpenIE fact.
- Do not select broad topical overlap and do not invent IDs.
- Return an empty list when no entity applies.

RepeatMem rows:
{json.dumps(compact, ensure_ascii=False)}

Query:
{query}

Return JSON:
{{"related_entity_ids":["R0001"]}}"""
    return [
        {"role": "system", "content": SELECTION_SYSTEM},
        {"role": "user", "content": prompt},
    ]


def validate_selected_entity_ids(
    response: Any, rows: Sequence[dict[str, Any]]
) -> list[str]:
    if not isinstance(response, dict) or not isinstance(
        response.get("related_entity_ids"), list
    ):
        raise ValueError("Selector response must contain related_entity_ids[]")
    valid = {row["entity_id"] for row in rows}
    selected = dedupe(response["related_entity_ids"])
    unknown = set(selected) - valid
    if unknown:
        raise ValueError(f"Selector returned unknown entity IDs: {sorted(unknown)}")
    return selected


def compose_retrieval(
    *,
    rows: Sequence[dict[str, Any]],
    selected_entity_ids: Sequence[str],
    opaque_to_original: dict[str, str],
    document_order: dict[str, int],
    baseline_ranked_ids: Sequence[str],
    top_k: int,
) -> tuple[list[str], dict[str, Any]]:
    """RepeatMem first, baseline's original top-k only, then chronological sort."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    known_original = set(document_order)
    if set(opaque_to_original.values()) != known_original:
        raise ValueError("Opaque/original mapping does not cover document order exactly")
    baseline = dedupe(baseline_ranked_ids)[:top_k]
    unknown_baseline = set(baseline) - known_original
    if unknown_baseline:
        raise ValueError(f"Unknown baseline document IDs: {sorted(unknown_baseline)}")
    valid_entities = {row["entity_id"] for row in rows}
    selected = dedupe(selected_entity_ids)
    if set(selected) - valid_entities:
        raise ValueError("Selected entity not present in index")
    selected_set = set(selected)
    linked_opaque = dedupe(
        posting["document_id"]
        for row in rows
        if row["entity_id"] in selected_set
        for posting in row.get("postings") or []
    )
    unknown_opaque = set(linked_opaque) - set(opaque_to_original)
    if unknown_opaque:
        raise ValueError(f"Index postings missing from mapping: {sorted(unknown_opaque)}")
    linked = dedupe(opaque_to_original[value] for value in linked_opaque)
    memory_within_budget = linked[:top_k]
    memory_set = set(memory_within_budget)
    baseline_fill = [
        document_id for document_id in baseline if document_id not in memory_set
    ][: max(0, top_k - len(memory_within_budget))]
    budgeted = dedupe([*memory_within_budget, *baseline_fill])
    final_ids = sorted(budgeted, key=document_order.__getitem__)
    return final_ids, {
        "retrieval_strategy": "repeatmem_priority_baseline_top_k_only_v1",
        "retrieval_budget": top_k,
        "selected_entity_ids": selected,
        "repeatmem_linked_opaque_document_ids": linked_opaque,
        "repeatmem_linked_document_ids": linked,
        "repeatmem_document_ids_within_budget": memory_within_budget,
        "repeatmem_document_ids_excluded_by_budget": linked[top_k:],
        "raw_baseline_top_k_ranked_document_ids": baseline,
        "baseline_fill_ranked_document_ids": baseline_fill,
        "final_chronological_document_ids": final_ids,
        "baseline_rank_below_top_k_used": False,
        "entity_values_in_answer_prompt": False,
    }


class RepeatIndex:
    def __init__(self, payload: dict[str, Any]) -> None:
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported RepeatMem index schema")
        corpora = payload.get("corpora")
        if not isinstance(corpora, dict):
            raise ValueError("Index corpora must be an object")
        for corpus_id, block in corpora.items():
            entities = (block or {}).get("entities")
            document_ids = (block or {}).get("document_ids")
            if not isinstance(entities, list) or not isinstance(document_ids, list):
                raise ValueError(f"Invalid index corpus: {corpus_id}")
            valid_documents = set(document_ids)
            entity_ids: set[str] = set()
            for row in entities:
                entity_id = str(row.get("entity_id") or "")
                postings = row.get("postings") or []
                posting_ids = [str(item.get("document_id") or "") for item in postings]
                if (
                    not entity_id
                    or entity_id in entity_ids
                    or len(set(posting_ids)) < 2
                    or set(posting_ids) - valid_documents
                ):
                    raise ValueError(f"Invalid index row: {corpus_id}/{entity_id}")
                entity_ids.add(entity_id)
        self.payload = payload
        self.corpora = corpora

    @classmethod
    def load(cls, path: str | Path) -> "RepeatIndex":
        return cls(load_json(path))

    def rows(self, corpus_id: str) -> list[dict[str, Any]]:
        if corpus_id not in self.corpora:
            raise KeyError(f"Corpus missing from RepeatMem index: {corpus_id}")
        return [dict(row) for row in self.corpora[corpus_id]["entities"]]

    def select(
        self,
        *,
        corpus_id: str,
        query: str,
        client: ModelClient,
        model: str,
        reasoning_effort: str | None,
        max_completion_tokens: int,
    ) -> tuple[list[str], dict[str, Any]]:
        rows = self.rows(corpus_id)
        if not rows:
            return [], {
                "stage": "repeatmem_query_entity_selection",
                "selector_called": False,
                "reason": "No eligible entity rows",
                "response": {"related_entity_ids": []},
            }
        messages = selection_messages(rows, query)
        response, trace = client.chat_json(
            stage="repeatmem_query_entity_selection",
            model=model,
            messages=messages,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
        )
        selected = validate_selected_entity_ids(response, rows)
        return selected, {
            "stage": "repeatmem_query_entity_selection",
            "selector_called": True,
            "messages": messages,
            "response": response,
            "selected_entity_ids": selected,
            "model_trace": trace,
        }
