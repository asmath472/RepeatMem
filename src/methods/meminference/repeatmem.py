"""Compile RepeatMem queries, rank soft-union candidates, and apply RRF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

# fusion algorithm import
from src.methods.meminference.fusion_algorithms import reciprocal_rank_fusion

from ..common import (
    SCHEMA_VERSION,
    ModelClient,
    dedupe,
    load_json,
)
from .selection_expression import (
    SELECTION_LANGUAGE,
    SelectionEvaluation,
    SelectionExpressionError,
    evaluate_selection_expression,
    validate_selection_expression_response,
)

SELECTION_SYSTEM = """You compile a safe RepeatMem document-selection expression.
Map query concepts to supplied key row IDs and combine their document posting sets with
Python-like boolean operators. Use only the documented DSL and supplied row IDs. Never
repeat `docs =` inside an expression. Choose the smallest sufficient set of semantic
keys. Return valid JSON containing exactly one selection_expression string."""


class SelectorValidationError(SelectionExpressionError):
    """All model attempts produced invalid selection expressions."""

    def __init__(self, message: str, attempts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.attempts = attempts


def selection_messages(rows: Sequence[dict[str, Any]], query: str) -> list[dict[str, str]]:
    compact = [
        {
            "entity_id": row["entity_id"],
            "canonical_entity": row["canonical_entity"],
            "entity_type": row["entity_type"],
            "aliases": row.get("aliases") or [],
            "description": row["description"],
            "occurrences": [
                {
                    "mention": occurrence["mention"],
                    "date": occurrence.get("date") or "",
                }
                for occurrence in row.get("postings") or []
            ],
        }
        for row in rows
    ]
    example_ids = [str(row["entity_id"]) for row in rows[:2]]
    if len(example_ids) == 2:
        example_expression = f'key("{example_ids[0]}") and not key("{example_ids[1]}")'
    elif example_ids:
        example_expression = f'key("{example_ids[0]}")'
    else:
        example_expression = "none()"
    example_response = json.dumps(
        {"selection_expression": example_expression}, ensure_ascii=False
    )
    prompt = f"""Compile one RepeatMem selection expression for this query.

DSL ({SELECTION_LANGUAGE}):
- `key("R0001")`: documents posted under one supplied key row.
- `X and Y`: strict same-document intersection (only when one document must contain both).
- `X or Y`: document-set union.
- `not X`: complement relative to every document in this corpus.
- Parentheses control precedence; Python precedence (`not`, `and`, `or`) also applies.
- `none()` selects no documents.
- Use `not` for an actual exclusion constraint, normally together with a positive key.
- Use `or` when a question needs multiple facts, events, people, projects,
  sessions, dates, comparisons, temporal ordering, summaries, or aggregation.
  Relevant evidence can live in different documents, so do not intersect those keys.
- Use `and` only when the query explicitly requires every selected concept.
  Evidence may be distributed: retrieval keeps each required key's postings and ranks
  documents by distance to the program's satisfying assignments.
- Choose the smallest sufficient set of directly relevant keys; do not enumerate every
  vaguely related row.
- Never invent row IDs, functions, attributes, comparisons, or other Python syntax.
- Return a bare expression. Do not include `docs =` anywhere.

To express "project A but not project B" after mapping concepts to rows:
`key("<A_ROW_ID>") and not key("<B_ROW_ID>")`

RepeatMem key rows:
{json.dumps(compact, ensure_ascii=False)}

Query:
{query}

Return valid JSON only. This is a syntax example using supplied IDs; select
keys according to the query rather than copying the example:
{example_response}"""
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
    selected_opaque_document_ids: Sequence[str] | None = None,
    selection_expression: str | None = None,
    repeatmem_ranking: Sequence[dict[str, Any]] | None = None,
    rrf_kappa: float = 60.0,
) -> tuple[list[str], dict[str, Any]]:
    """Fuse the native and scope-aware rankings, then order answer context."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    known_original = set(document_order)
    if set(opaque_to_original.values()) != known_original:
        raise ValueError("Opaque/original mapping does not cover document order exactly")
    baseline = dedupe(baseline_ranked_ids)
    unknown_baseline = set(baseline) - known_original
    if unknown_baseline:
        raise ValueError(f"Unknown baseline document IDs: {sorted(unknown_baseline)}")

    valid_entities = {row["entity_id"] for row in rows}
    selected = dedupe(selected_entity_ids)
    if set(selected) - valid_entities:
        raise ValueError("Selected entity not present in index")
    if selected_opaque_document_ids is None:
        selected_set = set(selected)
        linked_opaque = dedupe(
            posting["document_id"]
            for row in rows
            if row["entity_id"] in selected_set
            for posting in row.get("postings") or []
        )
        selection_document_source = "legacy_selected_key_union"
    else:
        linked_opaque = dedupe(str(value) for value in selected_opaque_document_ids)
        selection_document_source = "truth_cube_soft_union_distance_idf_v1"

    unknown_opaque = set(linked_opaque) - set(opaque_to_original)
    if unknown_opaque:
        raise ValueError(f"Index postings missing from mapping: {sorted(unknown_opaque)}")
    ranked_details = [dict(item) for item in (repeatmem_ranking or [])]
    if repeatmem_ranking is not None:
        detail_ids = [str(item.get("document_id") or "") for item in ranked_details]
        if detail_ids != linked_opaque:
            raise ValueError(
                "RepeatMem ranking details must match the ranked candidate list exactly"
            )
        if any(item.get("ranking_policy") != "truth_distance_idf" for item in ranked_details):
            raise ValueError("RepeatMem candidates must use truth-distance plus IDF")

    repeatmem = dedupe(opaque_to_original[value] for value in linked_opaque)


    # 이 부분에서 RRF 대신 다른 것을 적용할 수도 있어야 함.
    fused, fusion_details = reciprocal_rank_fusion(
        baseline, repeatmem, kappa=rrf_kappa
    )

    retrieval_budget = min(top_k, len(baseline))
    fused_within_budget = fused[:retrieval_budget]
    chronological = sorted(fused_within_budget, key=document_order.__getitem__)
    return chronological, {
        "retrieval_strategy": "equal_weight_rrf_v1",
        "rrf_kappa": rrf_kappa,
        "native_weight": 1.0,
        "repeatmem_weight": 1.0,
        "requested_retrieval_budget": top_k,
        "retrieval_budget": retrieval_budget,
        "selection_language": (
            SELECTION_LANGUAGE if selected_opaque_document_ids is not None else None
        ),
        "selection_expression": selection_expression,
        "selection_document_source": selection_document_source,
        "selected_entity_ids": selected,
        "referenced_entity_ids": selected,
        "repeatmem_linked_opaque_document_ids": linked_opaque,
        "repeatmem_linked_document_ids": repeatmem,
        "repeatmem_ranking": ranked_details,
        "native_ranked_document_ids": baseline,
        "fused_ranked_document_ids": fused,
        "fused_document_ids_within_budget": fused_within_budget,
        "fused_document_ids_excluded_by_budget": fused[retrieval_budget:],
        "fusion_ranking": fusion_details,
        "final_chronological_document_ids": chronological,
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
                    or not posting_ids
                    or len(set(posting_ids)) != len(posting_ids)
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

    def document_ids(self, corpus_id: str) -> list[str]:
        if corpus_id not in self.corpora:
            raise KeyError(f"Corpus missing from RepeatMem index: {corpus_id}")
        return [str(value) for value in self.corpora[corpus_id]["document_ids"]]

    def evaluate_expression(
        self,
        *,
        corpus_id: str,
        expression: str,
    ) -> SelectionEvaluation:
        return evaluate_selection_expression(
            expression,
            rows=self.rows(corpus_id),
            document_ids=self.document_ids(corpus_id),
        )

    def select(
        self,
        *,
        corpus_id: str,
        query: str,
        client: ModelClient,
        model: str,
        reasoning_effort: str | None,
        max_completion_tokens: int,
        validation_retries: int = 1,
    ) -> tuple[list[str], dict[str, Any]]:
        rows = self.rows(corpus_id)
        document_ids = self.document_ids(corpus_id)
        if not rows:
            return [], {
                "stage": "repeatmem_query_selection_expression",
                "selection_language": SELECTION_LANGUAGE,
                "selector_called": False,
                "reason": "No eligible entity rows",
                "response": {"selection_expression": "none()"},
                "selection_expression": "none()",
                "referenced_entity_ids": [],
                "positive_entity_ids": [],
                "negative_entity_ids": [],
                "truth_cubes": [],
                "strict_selected_opaque_document_ids": [],
                "repeatmem_ranking": [],
                "selected_opaque_document_ids": [],
            }
        messages = selection_messages(rows, query)
        attempts: list[dict[str, Any]] = []
        evaluation: SelectionEvaluation | None = None
        response: dict[str, Any] = {}
        trace: dict[str, Any] = {}
        attempt_messages = messages
        for attempt_index in range(max(0, validation_retries) + 1):
            response, trace = client.chat_json(
                stage=(
                    "repeatmem_query_selection_expression"
                    if attempt_index == 0
                    else "repeatmem_query_selection_expression_repair"
                ),
                model=model,
                messages=attempt_messages,
                max_completion_tokens=max_completion_tokens,
                reasoning_effort=reasoning_effort,
            )
            try:
                evaluation = validate_selection_expression_response(
                    response,
                    rows=rows,
                    document_ids=document_ids,
                )
                attempts.append(
                    {"attempt": attempt_index + 1, "response": response, "valid": True}
                )
                break
            except SelectionExpressionError as exc:
                attempts.append(
                    {
                        "attempt": attempt_index + 1,
                        "response": response,
                        "valid": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                if attempt_index >= max(0, validation_retries):
                    raise SelectorValidationError(str(exc), attempts) from exc
                attempt_messages = messages + [
                    {"role": "assistant", "content": json.dumps(response)},
                    {
                        "role": "user",
                        "content": (
                            "The selection_expression was invalid: "
                            f"{exc}. Correct it using only row IDs in the supplied "
                            "table. Return JSON only with one bare expression; never "
                            "write `docs =`. Use only key(), and, or, not, "
                            "parentheses, and none()."
                        ),
                    },
                ]
        assert evaluation is not None
        referenced = list(evaluation.referenced_entity_ids)
        return referenced, {
            "stage": "repeatmem_query_selection_expression",
            "selection_language": SELECTION_LANGUAGE,
            "selector_called": True,
            "messages": messages,
            "response": response,
            "selection_expression": evaluation.expression,
            "selected_entity_ids": referenced,
            "referenced_entity_ids": referenced,
            "positive_entity_ids": list(evaluation.positive_entity_ids),
            "negative_entity_ids": list(evaluation.negative_entity_ids),
            "truth_cubes": list(evaluation.truth_cubes),
            "strict_selected_opaque_document_ids": list(evaluation.document_ids),
            "repeatmem_ranking": list(evaluation.ranking_details),
            "selected_opaque_document_ids": list(evaluation.ranked_document_ids),
            "validation_attempts": attempts,
            "model_trace": trace,
        }
