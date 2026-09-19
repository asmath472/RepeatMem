"""Safe parser and set evaluator for RepeatMem selection expressions.

The syntax deliberately resembles a small Python assignment, but expressions
are never passed to ``eval`` or ``exec``. Only the explicitly handled AST nodes
below can affect the selected document set.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence


SELECTION_LANGUAGE = "repeatmem.selection-expression.v2"
MAX_EXPRESSION_CHARS = 32768
MAX_EXPRESSION_NODES = 4096
MAX_TRUTH_CUBES = 4096


class SelectionExpressionError(ValueError):
    """Raised when a selection expression is malformed or unsafe."""


@dataclass(frozen=True)
class SelectionEvaluation:
    expression: str
    # Exact Python-like set result. Kept separately for diagnostics and as a
    # ranking feature; retrieval uses ranked_document_ids.
    document_ids: tuple[str, ...]
    ranked_document_ids: tuple[str, ...]
    ranking_details: tuple[dict[str, Any], ...]
    referenced_entity_ids: tuple[str, ...]
    positive_entity_ids: tuple[str, ...]
    negative_entity_ids: tuple[str, ...]
    truth_cubes: tuple[dict[str, tuple[str, ...]], ...]


# Add future boolean operators here only after adding their AST node to the
# parser contract and documenting its set semantics.
_BOOL_SET_OPERATORS: dict[
    type[ast.boolop], Callable[[set[str], set[str]], set[str]]
] = {
    ast.And: set.intersection,
    ast.Or: set.union,
}


_DOCS_ASSIGNMENT = re.compile(r"\bdocs\s*=\s*")


def _normalize_model_expression(expression: str) -> str:
    """Repair harmless formatting mistakes without changing set semantics."""

    text = expression.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()

    # Models sometimes repeat the assignment on each boolean branch:
    # ``docs = key("R1") or docs = key("R2")``. Since ``docs`` cannot be read
    # as a value, every assignment marker after the first is unambiguously
    # redundant syntax and can safely be removed.
    matches = list(_DOCS_ASSIGNMENT.finditer(text))
    if len(matches) > 1:
        pieces: list[str] = []
        cursor = 0
        for match_index, match in enumerate(matches):
            pieces.append(text[cursor : match.start()])
            if match_index == 0:
                pieces.append("docs = ")
            cursor = match.end()
        pieces.append(text[cursor:])
        text = "".join(pieces)

    # A common model typo closes a variadic call with ``}``. Repair only the
    # unambiguous final-character case: no opening brace and exactly one
    # unmatched opening parenthesis.
    if (
        text.endswith("}")
        and "{" not in text
        and text.count("(") == text.count(")") + 1
    ):
        text = f"{text[:-1]})"
    return text


def _expression_root(expression: str) -> tuple[str, ast.expr]:
    if not isinstance(expression, str) or not expression.strip():
        raise SelectionExpressionError("Selection expression must be a non-empty string")
    text = _normalize_model_expression(expression)
    if len(text) > MAX_EXPRESSION_CHARS:
        raise SelectionExpressionError(
            f"Selection expression exceeds {MAX_EXPRESSION_CHARS} characters"
        )
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as exc:
        raise SelectionExpressionError(
            f"Invalid selection expression syntax: {exc.msg}"
        ) from exc
    if len(tree.body) != 1:
        raise SelectionExpressionError("Selection expression must contain one statement")
    statement = tree.body[0]
    if isinstance(statement, ast.Expr):
        root = statement.value
    elif isinstance(statement, ast.Assign):
        if (
            len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
            or statement.targets[0].id != "docs"
        ):
            raise SelectionExpressionError(
                "The only permitted assignment target is docs"
            )
        root = statement.value
    else:
        raise SelectionExpressionError(
            "Only an expression or a single docs = expression assignment is permitted"
        )
    if len(list(ast.walk(root))) > MAX_EXPRESSION_NODES:
        raise SelectionExpressionError(
            f"Selection expression exceeds {MAX_EXPRESSION_NODES} syntax nodes"
        )
    return text, root


class _SetExpressionEvaluator:
    def __init__(
        self, *, universe: set[str], postings_by_entity: dict[str, set[str]]
    ) -> None:
        self.universe = universe
        self.postings_by_entity = postings_by_entity
        self.referenced: list[str] = []
        self.positive: list[str] = []
        self.negative: list[str] = []

    @staticmethod
    def _remember(values: list[str], value: str) -> None:
        if value not in values:
            values.append(value)

    def _resolve_entity_id(self, entity_id: str) -> str:
        if entity_id in self.postings_by_entity:
            return entity_id
        raise SelectionExpressionError(
            f"Selection expression references unknown entity ID: {entity_id}"
        )


    def _postings(self, entity_id: str, *, negated: bool) -> set[str]:
        self._remember(self.referenced, entity_id)
        self._remember(self.negative if negated else self.positive, entity_id)
        return set(self.postings_by_entity[entity_id])

    def evaluate(self, node: ast.expr, *, negated: bool = False) -> set[str]:
        if isinstance(node, ast.BoolOp):
            operator = _BOOL_SET_OPERATORS.get(type(node.op))
            if operator is None:
                raise SelectionExpressionError("Unsupported boolean operator")
            values = [self.evaluate(value, negated=negated) for value in node.values]
            result = values[0]
            for value in values[1:]:
                result = operator(result, value)
            return result

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.universe - self.evaluate(node.operand, negated=not negated)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise SelectionExpressionError(
                    "Only direct key() and none() calls are permitted"
                )
            function_name = node.func.id
            if function_name == "key":
                if (
                    len(node.args) != 1
                    or not isinstance(node.args[0], ast.Constant)
                    or not isinstance(node.args[0].value, str)
                ):
                    raise SelectionExpressionError(
                        "key() requires exactly one quoted entity row ID"
                    )
                entity_id = self._resolve_entity_id(node.args[0].value)
                return self._postings(entity_id, negated=negated)
            if function_name == "none":
                if node.args:
                    raise SelectionExpressionError("none() does not accept arguments")
                return set()
            raise SelectionExpressionError(
                f"Unsupported selection function: {function_name}"
            )

        raise SelectionExpressionError(
            f"Unsupported selection syntax: {type(node).__name__}"
        )


TruthCube = tuple[frozenset[str], frozenset[str]]


def _merge_truth_cubes(left: TruthCube, right: TruthCube) -> TruthCube | None:
    """Intersect two partial assignments, rejecting contradictory literals."""

    positive = left[0] | right[0]
    negative = left[1] | right[1]
    if positive & negative:
        return None
    return frozenset(positive), frozenset(negative)


def _minimize_truth_cubes(cubes: Sequence[TruthCube]) -> list[TruthCube]:
    """Remove duplicate and subsumed cubes without changing their truth set."""

    unique = sorted(
        set(cubes),
        key=lambda cube: (
            len(cube[0]) + len(cube[1]),
            tuple(sorted(cube[0])),
            tuple(sorted(cube[1])),
        ),
    )
    kept: list[TruthCube] = []
    for cube in unique:
        if any(
            previous[0].issubset(cube[0])
            and previous[1].issubset(cube[1])
            for previous in kept
        ):
            continue
        kept.append(cube)
    return kept


def _truth_cubes(
    node: ast.expr,
    *,
    evaluator: _SetExpressionEvaluator,
    negated: bool = False,
) -> list[TruthCube]:
    """Return an exact DNF-like representation of satisfying assignments.

    Each cube fixes only the literals required by one satisfying region; all
    omitted variables are free. This avoids materializing all 2**n assignments
    for common Boolean forms while preserving the exact truth set.
    """

    children: list[ast.expr]
    child_negated = negated
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise SelectionExpressionError("Unsupported boolean operator")
        combine_with_and = isinstance(node.op, ast.And) != negated
        children = list(node.values)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _truth_cubes(
            node.operand, evaluator=evaluator, negated=not negated
        )
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise SelectionExpressionError(
                "Only direct key() and none() calls are permitted"
            )
        function_name = node.func.id
        if function_name == "key":
            if (
                len(node.args) != 1
                or not isinstance(node.args[0], ast.Constant)
                or not isinstance(node.args[0].value, str)
            ):
                raise SelectionExpressionError(
                    "key() requires exactly one quoted entity row ID"
                )
            entity_id = evaluator._resolve_entity_id(node.args[0].value)
            return [
                (
                    frozenset() if negated else frozenset((entity_id,)),
                    frozenset((entity_id,)) if negated else frozenset(),
                )
            ]
        if function_name == "none":
            if node.args:
                raise SelectionExpressionError("none() does not accept arguments")
            return [(frozenset(), frozenset())] if negated else []
        else:
            raise SelectionExpressionError(
                f"Unsupported selection function: {function_name}"
            )
    else:
        raise SelectionExpressionError(
            f"Unsupported selection syntax: {type(node).__name__}"
        )

    child_cubes = [
        _truth_cubes(child, evaluator=evaluator, negated=child_negated)
        for child in children
    ]
    if not combine_with_and:
        result = _minimize_truth_cubes(
            [cube for alternatives in child_cubes for cube in alternatives]
        )
        if len(result) > MAX_TRUTH_CUBES:
            raise SelectionExpressionError(
                f"Selection expression exceeds {MAX_TRUTH_CUBES} truth cubes"
            )
        return result

    result: list[TruthCube] = [(frozenset(), frozenset())]
    for alternatives in child_cubes:
        merged: list[TruthCube] = []
        for left in result:
            for right in alternatives:
                cube = _merge_truth_cubes(left, right)
                if cube is not None:
                    merged.append(cube)
        result = _minimize_truth_cubes(merged)
        if len(result) > MAX_TRUTH_CUBES:
            raise SelectionExpressionError(
                f"Selection expression exceeds {MAX_TRUTH_CUBES} truth cubes"
            )
        if not result:
            break
    return result


def _distance_to_truth_set(
    present_entity_ids: set[str], truth_cubes: Sequence[TruthCube]
) -> int | None:
    """Exact shortest Hamming-path distance to the Boolean truth set."""

    if not truth_cubes:
        return None
    return min(
        len(positive - present_entity_ids) + len(negative & present_entity_ids)
        for positive, negative in truth_cubes
    )


def evaluate_selection_expression(
    expression: str,
    *,
    rows: Sequence[dict[str, Any]],
    document_ids: Sequence[str],
) -> SelectionEvaluation:
    """Rank Algorithm 2 soft-union candidates by logical distance and IDF."""

    ordered_documents = [str(value) for value in document_ids]
    if len(set(ordered_documents)) != len(ordered_documents):
        raise SelectionExpressionError("Corpus document IDs must be unique")
    universe = set(ordered_documents)
    postings_by_entity: dict[str, set[str]] = {}
    for row in rows:
        entity_id = str(row.get("entity_id") or "")
        if not entity_id or entity_id in postings_by_entity:
            raise SelectionExpressionError("Entity rows must have unique non-empty IDs")
        postings = {
            str(posting.get("document_id") or "")
            for posting in (row.get("postings") or [])
        }
        unknown = postings - universe
        if "" in postings or unknown:
            raise SelectionExpressionError(
                f"Entity {entity_id} has postings outside the corpus: {sorted(unknown)}"
            )
        postings_by_entity[entity_id] = postings

    text, root = _expression_root(expression)
    evaluator = _SetExpressionEvaluator(
        universe=universe, postings_by_entity=postings_by_entity
    )
    selected = evaluator.evaluate(root)
    positive_entity_ids = tuple(evaluator.positive)
    negative_entity_ids = tuple(evaluator.negative)

    truth_cubes = _truth_cubes(root, evaluator=evaluator)
    # Algorithm 2: soft-union each cube's required postings. A cube with no
    # required key contributes the corpus complement of its forbidden keys.
    candidates: set[str] = set()
    for required, forbidden in truth_cubes:
        if required:
            for entity_id in required:
                candidates.update(postings_by_entity[entity_id])
        else:
            excluded: set[str] = set()
            for entity_id in forbidden:
                excluded.update(postings_by_entity[entity_id])
            candidates.update(universe - excluded)
    scored: list[dict[str, Any]] = []
    distance_cache: dict[frozenset[str], int | None] = {}
    referenced = tuple(evaluator.referenced)
    for document_id in candidates:
        present = frozenset(
            entity_id
            for entity_id in referenced
            if document_id in postings_by_entity[entity_id]
        )
        if present not in distance_cache:
            distance_cache[present] = _distance_to_truth_set(
                set(present), truth_cubes
            )
        distance = distance_cache[present]
        if distance is None:
            continue
        matched_positive_entity_ids = [
            entity_id
            for entity_id in positive_entity_ids
            if entity_id in present
        ]
        idf_sum = sum(
            math.log(
                (len(ordered_documents) + 1)
                / (len(postings_by_entity[entity_id]) + 1)
            )
            + 1.0
            for entity_id in matched_positive_entity_ids
        )
        scored.append(
            {
                "document_id": document_id,
                "ranking_policy": "truth_distance_idf",
                "truth_set_distance": distance,
                "matched_positive_entity_ids": matched_positive_entity_ids,
                "idf_sum": idf_sum,
                "present_referenced_entity_ids": sorted(present),
                "strict_boolean_match": distance == 0,
            }
        )
    scored.sort(
        key=lambda item: (
            int(item["truth_set_distance"]),
            -float(item["idf_sum"]),
            str(item["document_id"]),
        )
    )
    return SelectionEvaluation(
        expression=text,
        document_ids=tuple(
            value for value in ordered_documents if value in selected
        ),
        ranked_document_ids=tuple(str(item["document_id"]) for item in scored),
        ranking_details=tuple(scored),
        referenced_entity_ids=referenced,
        positive_entity_ids=positive_entity_ids,
        negative_entity_ids=negative_entity_ids,
        truth_cubes=tuple(
            {
                "required_key_ids": tuple(sorted(required)),
                "forbidden_key_ids": tuple(sorted(forbidden)),
            }
            for required, forbidden in truth_cubes
        ),
    )


def validate_selection_expression_response(
    response: Any,
    *,
    rows: Sequence[dict[str, Any]],
    document_ids: Sequence[str],
) -> SelectionEvaluation:
    """Validate the model's JSON envelope and safely evaluate its DSL string."""

    if (
        not isinstance(response, dict)
        or set(response) != {"selection_expression"}
        or not isinstance(response.get("selection_expression"), str)
    ):
        raise SelectionExpressionError(
            "Selector response must contain exactly one selection_expression string"
        )
    return evaluate_selection_expression(
        response["selection_expression"],
        rows=rows,
        document_ids=document_ids,
    )
