#!/usr/bin/env python3
"""Offline ablations from saved retrieval runs and cached construction outputs."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Sequence

from methods.memconstruct.openie import aggregate_entity_index

BENCH_DIRS = {
    "longmemeval": "longmemeval",
    "beam": "beam/100K-all",
    "membench": "membench/smoke-aggregative",
}
BASELINES = ("a_mem", "mem0", "lightmem")
FULL_DIR = "comparison-truth-distance-idf"
NO_IDF_DIR = "comparison-truth-distance"


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dedupe(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    output = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            output.append(text)
    return output


class OldDSL(ast.NodeTransformer):
    """Rewrite legacy any_of/all_of into key() Boolean expressions."""
    def visit_Call(self, node: ast.Call) -> ast.expr:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return node
        name = node.func.id
        if name not in {"any_of", "all_of"}:
            return node
        children = []
        for arg in node.args:
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                raise ValueError(f"{name} arguments must be quoted key IDs")
            children.append(ast.Call(func=ast.Name(id="key", ctx=ast.Load()),
                                     args=[ast.Constant(value=arg.value)], keywords=[]))
        if not children:
            empty = ast.Call(func=ast.Name(id="none", ctx=ast.Load()), args=[], keywords=[])
            return empty if name == "any_of" else ast.UnaryOp(op=ast.Not(), operand=empty)
        if len(children) == 1:
            return children[0]
        return ast.BoolOp(op=ast.Or() if name == "any_of" else ast.And(), values=children)


def parse_program(expression: str | None) -> ast.expr:
    text = str(expression or "").strip()
    if not text or text == "none()":
        return ast.Call(func=ast.Name(id="none", ctx=ast.Load()), args=[], keywords=[])
    tree = ast.parse(text, mode="exec")
    if len(tree.body) != 1:
        raise ValueError("Expected exactly one selection expression")
    stmt = tree.body[0]
    if isinstance(stmt, ast.Expr):
        root = stmt.value
    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
        if not isinstance(target, ast.Name) or target.id != "docs":
            raise ValueError("Only docs = expression assignments are supported")
        root = stmt.value
    else:
        raise ValueError("Unsupported selection expression statement")
    return ast.fix_missing_locations(OldDSL().visit(root))


class RemapKeyIds(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def visit_Call(self, node: ast.Call) -> ast.expr:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "key" and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            target = self.mapping.get(node.args[0].value)
            if target is None:
                return ast.Call(func=ast.Name(id="none", ctx=ast.Load()), args=[], keywords=[])
            node.args[0] = ast.Constant(value=target)
        return node


def remap_program(root: ast.expr, source_rows: Sequence[dict[str, Any]],
                  target_rows: Sequence[dict[str, Any]]) -> ast.expr:
    phrase = lambda row: str(row.get("normalized_phrase") or row.get("canonical_entity") or "")
    old = {str(row["entity_id"]): phrase(row) for row in source_rows}
    new = {phrase(row): str(row["entity_id"]) for row in target_rows}
    remap = {key: new[value] for key, value in old.items() if value in new}
    parsed = ast.parse(ast.unparse(root), mode="eval").body
    return ast.fix_missing_locations(RemapKeyIds(remap).visit(parsed))


Cube = tuple[frozenset[str], frozenset[str]]


def join_cube(a: Cube, b: Cube) -> Cube | None:
    positive, negative = a[0] | b[0], a[1] | b[1]
    return None if positive & negative else (positive, negative)


def minimize(cubes: Sequence[Cube]) -> list[Cube]:
    ordered = sorted(set(cubes), key=lambda c: (len(c[0]) + len(c[1]), sorted(c[0]), sorted(c[1])))
    output: list[Cube] = []
    for cube in ordered:
        if not any(pos <= cube[0] and neg <= cube[1] for pos, neg in output):
            output.append(cube)
    return output


def cubes_for(node: ast.expr, negated: bool = False) -> list[Cube]:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return cubes_for(node.operand, not negated)
    if isinstance(node, ast.BoolOp):
        alternatives = [cubes_for(child, negated) for child in node.values]
        is_or = isinstance(node.op, ast.Or) != negated
        if is_or:
            return minimize([cube for group in alternatives for cube in group])
        current: list[Cube] = [(frozenset(), frozenset())]
        for group in alternatives:
            current = minimize([merged for x in current for y in group
                                if (merged := join_cube(x, y)) is not None])
        return current
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "none":
            return [(frozenset(), frozenset())] if negated else []
        if node.func.id == "key" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            key_id = str(node.args[0].value)
            return [(frozenset(), frozenset({key_id}))] if negated else [(frozenset({key_id}), frozenset())]
    raise ValueError(f"Unsupported selection syntax: {type(node).__name__}")


def eval_set(node: ast.expr, universe: set[str], postings: dict[str, set[str]]) -> set[str]:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return universe - eval_set(node.operand, universe, postings)
    if isinstance(node, ast.BoolOp):
        sets = [eval_set(child, universe, postings) for child in node.values]
        result = sets[0] if sets else set()
        for current in sets[1:]:
            result = result & current if isinstance(node.op, ast.And) else result | current
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "none":
            return set()
        if node.func.id == "key" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            return set(postings.get(str(node.args[0].value), set()))
    raise ValueError(f"Unsupported selection syntax: {type(node).__name__}")


def positives(node: ast.expr, negated: bool = False) -> set[str]:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return positives(node.operand, not negated)
    if isinstance(node, ast.BoolOp):
        return set().union(*(positives(child, negated) for child in node.values))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "key" and not negated
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)):
        return {str(node.args[0].value)}
    return set()


def make_postings(rows: Sequence[dict[str, Any]]) -> dict[str, set[str]]:
    return {str(row["entity_id"]): {
        str(item["document_id"]) for item in (row.get("postings") or [])
    } for row in rows}


def rank_program(root: ast.expr, rows: Sequence[dict[str, Any]], doc_ids: Sequence[str],
                 native_ranks: dict[str, int], mode: str) -> tuple[list[str], list[str]]:
    universe, postings = set(map(str, doc_ids)), make_postings(rows)
    cubes = cubes_for(root)
    positive = positives(root)
    referenced = set().union(*(p | n for p, n in cubes)) if cubes else set()
    idf = {key: math.log((len(universe) + 1) / (len(postings.get(key, set())) + 1)) + 1
           for key in referenced}
    if mode == "strict":
        candidates = eval_set(root, universe, postings)
        active = cubes
    elif mode == "positive_union":
        candidates = set().union(*(postings.get(key, set()) for key in positive)) if positive else set()
        active = cubes
    else:
        active = minimize([(p, frozenset()) for p, _n in cubes]) if mode == "no_negation" else cubes
        candidates: set[str] = set()
        for required, forbidden in active:
            if required:
                for key in required:
                    candidates.update(postings.get(key, set()))
            else:
                excluded = set().union(*(postings.get(key, set()) for key in forbidden)) if forbidden else set()
                candidates.update(universe - excluded)
    present = {doc: {key for key in referenced if doc in postings.get(key, set())} for doc in candidates}

    def score(doc: str) -> tuple[Any, ...]:
        matched = present[doc] & positive
        specificity = sum(idf[key] for key in matched)
        if mode in {"strict", "positive_union", "key_coverage"}:
            return (-len(matched), -specificity, native_ranks.get(doc, 10**9), doc)
        distance = min((len(p - present[doc]) + len(n & present[doc]) for p, n in active), default=10**9)
        if mode == "no_idf":
            return (distance, -len(matched), native_ranks.get(doc, 10**9), doc)
        return (distance, -specificity, -len(matched), native_ranks.get(doc, 10**9), doc)

    return sorted(candidates, key=score), sorted(candidates)


def convert_ids(values: Sequence[str], mapping: dict[str, str]) -> list[str]:
    return dedupe(mapping[value] for value in values if value in mapping)


def rank_fusion(native: Sequence[str], repeatmem: Sequence[str], kind: str) -> list[str]:
    rankings = [dedupe(native), dedupe(repeatmem)]
    docs = dedupe(item for ranking in rankings for item in ranking)
    ranks = [{doc: pos for pos, doc in enumerate(ranking, 1)} for ranking in rankings]
    lengths = [len(ranking) for ranking in rankings]
    first_seen = {doc: pos for pos, doc in enumerate(docs)}
    scores: dict[str, float] = {}
    for doc in docs:
        if kind == "rrf":
            value = sum(1 / (60 + row[doc]) for row in ranks if doc in row)
        elif kind == "combsum":
            value = sum(1 if n <= 1 else (n - row[doc]) / (n - 1)
                        for row, n in zip(ranks, lengths) if doc in row)
        elif kind == "rbc":
            value = sum(0.2 * 0.8 ** (row[doc] - 1) for row in ranks if doc in row)
        else:
            raise ValueError(kind)
        scores[doc] = value
    return sorted(docs, key=lambda doc: (
        -scores[doc], -sum(doc in row for row in ranks),
        min(row.get(doc, 10**9) for row in ranks), first_seen[doc], doc
    ))


def calc_metrics(ranking: Sequence[str], pool: Sequence[str], gold: Sequence[str],
                 native: Sequence[str], budget: int) -> dict[str, Any]:
    top, expected = dedupe(ranking)[:budget], set(gold)
    hits, native_hits = set(top) & expected, set(dedupe(native)[:budget]) & expected
    dcg = sum(1 / math.log2(i + 1) for i, doc in enumerate(top, 1) if doc in expected)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(budget, len(expected)) + 1))
    return {
        "gold_count": len(expected), "budget": budget, "retrieved_document_ids": top,
        "recall_at_10": len(hits) / len(expected) if expected else None,
        "ndcg_at_10": dcg / ideal if ideal else None,
        "fc_at_10": float(expected.issubset(top)) if expected else None,
        "candidate_count": len(set(pool)),
        "candidate_recall": len(set(pool) & expected) / len(expected) if expected else None,
        "rescued_gold_count": len(hits - native_hits),
        "displaced_gold_count": len(native_hits - hits),
    }


def load_mapping(path: Path) -> dict[str, dict[str, str]]:
    data = read_json(path)
    return {str(cid): {str(row["document_id"]): str(row["original_session_id"])
                       for row in block.get("documents", [])}
            for cid, block in data.get("corpora", {}).items()}


def load_gold(root: Path, dataset: Path) -> dict[str, list[str]]:
    path = root / "gold_session_ids.json"
    if path.is_file():
        answers = read_json(path).get("answers")
        if isinstance(answers, dict):
            return {str(qid): dedupe(values or []) for qid, values in answers.items()}
    result: dict[str, list[str]] = {}
    if dataset.is_file():
        data = read_json(dataset)
        if isinstance(data, dict):
            data = data.get("records", data.get("data", []))
        for corpus in data if isinstance(data, list) else []:
            cid = str(corpus.get("question_id") or "")
            for qa in corpus.get("qa_pairs") or [corpus]:
                qid = str(qa.get("question_id") or cid)
                result[qid] = dedupe(qa.get("answer_session_ids") or corpus.get("answer_session_ids") or [])
    return result


def query_types(dataset: Path, qids: set[str]) -> dict[str, str]:
    if not dataset.is_file():
        return {}
    data = read_json(dataset)
    if isinstance(data, dict):
        data = data.get("records", data.get("data", []))
    result = {}
    for corpus in data if isinstance(data, list) else []:
        cid = str(corpus.get("question_id") or "")
        for qa in corpus.get("qa_pairs") or [corpus]:
            qid = str(qa.get("question_id") or cid)
            if qid in qids:
                result[qid] = str(qa.get("question_type") or corpus.get("question_type") or "unknown")
        if cid in qids and cid not in result:
            result[cid] = str(corpus.get("question_type") or "unknown")
    return result


def make_index_variants(root: Path, index: dict[str, Any]) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], float]:
    started = time.perf_counter()
    output: dict[str, dict[str, list[dict[str, Any]]]] = {"min_df_2": {}, "no_anchor_check": {}}
    for corpus_id in index["corpora"]:
        cache = root / "index-build" / str(corpus_id) / "ner_results.json"
        if not cache.is_file():
            for candidate in (root / "index-build").glob("*/ner_results.json"):
                report = candidate.parent / "build_report.json"
                if report.is_file() and read_json(report).get("corpus_id") == corpus_id:
                    cache = candidate
                    break
        if not cache.is_file():
            raise FileNotFoundError(f"Cached NER output missing for {corpus_id}: {cache}")
        chunks = read_json(cache).get("chunks") or []
        anchored = [{"document_id": c["document_id"], "source_id": c["source_id"],
                     "date": c.get("date") or "", "named_entities": c.get("named_entities") or []}
                    for c in chunks]
        rows_2, _ = aggregate_entity_index(anchored, minimum_distinct_documents=2)
        unanchored = [{**c, "named_entities": dedupe([
            *(c.get("named_entities") or []), *(c.get("rejected_unanchored_entities") or [])
        ])} for c in chunks]
        rows_no_anchor, _ = aggregate_entity_index(unanchored, minimum_distinct_documents=1)
        output["min_df_2"][str(corpus_id)] = rows_2
        output["no_anchor_check"][str(corpus_id)] = rows_no_anchor
    return output, time.perf_counter() - started


def aggregate(rows: Sequence[dict[str, Any]], group_keys: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(key) or "") for key in group_keys)].append(row)
    result = []
    for keys, values in sorted(groups.items()):
        eligible = [row for row in values if row["gold_count"]]
        summary = dict(zip(group_keys, keys))
        summary["query_count"] = len(values)
        summary["queries_with_gold"] = len(eligible)
        for dest, src in (
            ("recall_at_10_pct", "recall_at_10"),
            ("ndcg_at_10_pct", "ndcg_at_10"),
            ("fc_at_10_pct", "fc_at_10"),
            ("candidate_recall_pct", "candidate_recall"),
        ):
            summary[dest] = 100 * fmean(row[src] for row in eligible) if eligible else None
        summary["mean_candidate_count"] = fmean(row["candidate_count"] for row in values) if values else 0
        summary["mean_rescued_gold"] = fmean(row["rescued_gold_count"] for row in eligible) if eligible else None
        summary["mean_displaced_gold"] = fmean(row["displaced_gold_count"] for row in eligible) if eligible else None
        result.append(summary)
    return result


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(name: str, root: Path, output: Path,
                  baselines: Sequence[str], limit: int) -> list[dict[str, Any]]:
    full_dir, noidf_dir = root / FULL_DIR, root / NO_IDF_DIR
    index_path, mapping_path = root / "repeatmem-index.json", root / "prepared" / "mapping.json"
    if not index_path.is_file() or not mapping_path.is_file():
        raise FileNotFoundError(f"Missing saved index/mapping under {root}")
    index, mapping = read_json(index_path), load_mapping(mapping_path)
    variants, derived_seconds = make_index_variants(root, index)
    query_rows: list[dict[str, Any]] = []

    for baseline in baselines:
        full_file = full_dir / baseline / "retrieval.json"
        noidf_file = noidf_dir / baseline / "retrieval.json"
        if not full_file.is_file() or not noidf_file.is_file():
            raise FileNotFoundError(f"Missing full/no-IDF result: {name}/{baseline}")
        full, noidf = read_json(full_file), read_json(noidf_file)
        full_records = {str(row["question_id"]): row for row in full.get("records", [])}
        noidf_records = {str(row["question_id"]): row for row in noidf.get("records", [])}
        if full_records.keys() != noidf_records.keys():
            raise ValueError(f"Full and no-IDF query IDs differ: {name}/{baseline}")
        dataset = Path(str(full.get("dataset") or ""))
        gold_map = load_gold(root, dataset)
        types = query_types(dataset, set(full_records))
        qids = list(full_records)[:limit or None]

        for qid in qids:
            record, record_noidf = full_records[qid], noidf_records[qid]
            corpus_id = str(record.get("corpus_id") or "")
            trace = record["conditions"]["baseline_repeatmem"].get("retrieval") or {}
            trace_noidf = record_noidf["conditions"]["baseline_repeatmem"].get("retrieval") or {}
            native_trace = record["conditions"]["baseline"].get("retrieval") or {}
            native = dedupe(native_trace.get("raw_baseline_top_k_ranked_document_ids")
                            or native_trace.get("baseline_fill_ranked_document_ids") or [])
            budget = min(10, len(native))
            if budget == 0:
                continue
            to_original = mapping.get(corpus_id, {})
            to_opaque = {original: opaque for opaque, original in to_original.items()}
            block = index["corpora"][corpus_id]
            base_rows, doc_ids = block.get("entities") or [], block.get("document_ids") or []
            root_expr = parse_program(trace.get("selection_expression"))
            native_opaque_rank = {opaque: i for i, doc in enumerate(native, 1)
                                  if (opaque := to_opaque.get(doc))}
            recomputed, candidates_opaque = rank_program(root_expr, base_rows, doc_ids,
                                                           native_opaque_rank, "soft_full")
            candidates = convert_ids(candidates_opaque, to_original)
            repeat = dedupe(trace.get("repeatmem_linked_document_ids") or []) or convert_ids(recomputed, to_original)
            trace_without_idf = dedupe(trace_noidf.get("repeatmem_linked_document_ids") or [])
            if not trace_without_idf:
                trace_without_idf = convert_ids(trace_noidf.get("repeatmem_linked_opaque_document_ids") or [], to_original)
            fusion_candidate_pool = dedupe([*native, *candidates])
            rrf = rank_fusion(native, repeat, "rrf")
            reserve = math.ceil(budget / 2)
            native_half = native[:reserve] + [doc for doc in rrf if doc not in set(native[:reserve])]
            specs: dict[str, tuple[list[str], list[str]]] = {
                "native_only": (native, native),
                "repeatmem_only": (repeat, candidates),
                "repeatmem_full": (repeat, candidates),
                "repeatmem_no_idf": (trace_without_idf, candidates),
                "rrf": (rrf, fusion_candidate_pool),
                "combsum": (rank_fusion(native, repeat, "combsum"), fusion_candidate_pool),
                "rbc": (rank_fusion(native, repeat, "rbc"), fusion_candidate_pool),
                "native_half_reserve_rrf": (native_half, fusion_candidate_pool),
            }
            for variant, mode in (("strict_boolean", "strict"),
                                  ("positive_union", "positive_union"),
                                  ("no_negation", "no_negation"),
                                  ("key_coverage", "key_coverage")):
                ranked, pool = rank_program(root_expr, base_rows, doc_ids, native_opaque_rank, mode)
                specs[variant] = (convert_ids(ranked, to_original), convert_ids(pool, to_original))
            for variant in ("min_df_2", "no_anchor_check"):
                alt_rows = variants[variant].get(corpus_id, [])
                alt_expr = remap_program(root_expr, base_rows, alt_rows)
                ranked, pool = rank_program(alt_expr, alt_rows, doc_ids, native_opaque_rank, "soft_full")
                specs[variant] = (convert_ids(ranked, to_original), convert_ids(pool, to_original))

            gold = gold_map.get(qid, [])
            for variant, (ranking, pool) in specs.items():
                query_rows.append({
                    "benchmark": name, "baseline": baseline, "variant": variant,
                    "question_id": qid, "corpus_id": corpus_id,
                    "question_type": types.get(qid, "unknown"),
                    **calc_metrics(ranking, pool, gold, native, budget),
                })
    output.mkdir(parents=True, exist_ok=True)
    summaries = aggregate(query_rows, ("benchmark", "baseline", "variant"))
    write_csv(output / f"{name}-summary.csv", summaries)
    write_csv(output / f"{name}-by-query-type.csv",
              aggregate(query_rows, ("benchmark", "baseline", "variant", "question_type")))
    write_json(output / f"{name}-per-query.json", {"records": query_rows})
    write_json(output / f"{name}-manifest.json", {
        "benchmark": name, "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "query_count": len({row["question_id"] for row in query_rows}),
        "baselines": list(baselines), "budget": "min(10, native ranking length)",
        "inputs": {"full": str(full_dir), "no_idf": str(noidf_dir),
                   "index": str(index_path), "mapping": str(mapping_path)},
        "derived_index_reaggregation_seconds": derived_seconds,
        "construction_variants": ["min_df_2", "no_anchor_check"],
        "llm_or_embedding_calls": 0,
        "construction_note": "NER caches are reaggregated; query programs are frozen and remapped by normalized phrase.",
    })
    return summaries


def write_markdown(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    lines = [
        "# Exp4.3 RepeatMem Ablation Results", "",
        "Macro averages over queries with non-empty oracle sets. Output budget is min(10, native result length); percentage metrics are on a 0–100 scale.", "",
        "| Benchmark | Native method | Variant | Recall@10 | nDCG@10 | FC@10 | Candidate recall | Candidates/query | Gold rescued/query | Gold displaced/query |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def fmt(key: str, digits: int = 2) -> str:
            value = row.get(key)
            return "—" if value is None else f"{float(value):.{digits}f}"
        lines.append(
            f"| {row['benchmark']} | {row['baseline']} | {row['variant']} | "
            f"{fmt('recall_at_10_pct')} | {fmt('ndcg_at_10_pct')} | {fmt('fc_at_10_pct')} | "
            f"{fmt('candidate_recall_pct')} | {fmt('mean_candidate_count')} | "
            f"{fmt('mean_rescued_gold', 3)} | {fmt('mean_displaced_gold', 3)} |"
        )
    lines.extend(["", "The min_df_2 and no_anchor_check indexes are derived from cached NER outputs with the query program frozen. Reaggregation time is not full LLM construction time.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/exp4.3_ablation"))
    parser.add_argument("--benchmarks", nargs="+", choices=tuple(BENCH_DIRS), default=list(BENCH_DIRS))
    parser.add_argument("--baselines", nargs="+", choices=BASELINES, default=list(BASELINES))
    parser.add_argument("--limit", type=int, default=0, help="Limit queries per benchmark; 0 means all")
    args = parser.parse_args()
    if args.limit < 0:
        raise ValueError("--limit must be nonnegative")
    artifacts, output = args.artifacts_root.expanduser().resolve(), args.output_root.expanduser().resolve()
    summaries = []
    manifest = {
        "schema_version": "repeatmem.exp4.3-ablation.v1",
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "artifacts_root": str(artifacts), "output_root": str(output),
        "baselines": list(args.baselines), "query_limit": args.limit,
        "llm_or_embedding_calls": 0,
        "variants": ["native_only", "repeatmem_only", "strict_boolean", "positive_union",
                     "no_negation", "key_coverage", "repeatmem_no_idf", "repeatmem_full",
                     "min_df_2", "no_anchor_check", "rrf", "combsum", "rbc",
                     "native_half_reserve_rrf"],
    }
    for benchmark in args.benchmarks:
        root = artifacts / BENCH_DIRS[benchmark]
        print(f"[ablation] {benchmark}", flush=True)
        result = run_benchmark(benchmark, root, output, args.baselines, args.limit)
        summaries.extend(result)
        manifest.setdefault("benchmarks", {})[benchmark] = {
            "path": str(root), "result": str(output / f"{benchmark}-summary.csv"),
        }
    write_csv(output / "summary.csv", summaries)
    write_markdown(output / "summary.md", summaries)
    write_json(output / "manifest.json", manifest)
    print(f"Wrote {output / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
