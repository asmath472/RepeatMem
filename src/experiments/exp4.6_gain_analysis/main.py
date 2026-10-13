#!/usr/bin/env python3
"""Compare three standalone RepeatMem scope retrieval strategies.

All conditions share the same index, construction corpus, query, oracle, and
top-k. The saved LLM key selection is replayed without calling the selector.
Embeddings are cached by model and exact text to permit safe resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm

# Permit `python src/experiments/exp4.6_gain_analysis/main.py` from the repo.
SRC_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.exp1_retrieval.evaluate import metrics_at_k


SCHEMA = "repeatmem.gain-analysis.v1"
MAX_EMBEDDING_INPUT_TOKENS = 8000  # Below the API's 8192-token limit.
# The paper replays one saved selection across AMLs. This archived path also
# contains the oracle and RepeatMem-only candidate ranking needed here.
SELECTION_ARCHIVE = "mem0"
BENCHMARK_ROOTS = {
    "longmemeval": "longmemeval",
    "beam": "beam/100K-all",
    "membench": "membench/smoke-aggregative",
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(vector):
    norm = math.sqrt(sum(float(x) ** 2 for x in vector))
    if not norm:
        raise ValueError("Zero-length embedding")
    return [float(x) / norm for x in vector]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


class Embeddings:
    def __init__(self, cache: Path | None, model: str, dry_run: bool, workers: int = 32):
        self.cache, self.model, self.dry_run = cache, model, dry_run
        self.workers = workers
        self.db = None
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(cache)
            self.db.execute("CREATE TABLE IF NOT EXISTS embeddings (model TEXT, text_hash TEXT, vector TEXT, PRIMARY KEY (model, text_hash))")
        self.clients = threading.local()
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.new_count = 0
        self.truncated_count = 0
        try:
            import tiktoken
            self.encoding = tiktoken.encoding_for_model(model)
        except (ImportError, KeyError):
            self.encoding = None

    def _input_text(self, text: str) -> str:
        """Return a bounded request string; byte fallback is conservative."""
        if self.encoding is None:
            encoded = text.encode("utf-8")
            if len(encoded) <= MAX_EMBEDDING_INPUT_TOKENS:
                return text
            self.truncated_count += 1
            return encoded[:MAX_EMBEDDING_INPUT_TOKENS].decode("utf-8", errors="ignore")
        tokens = self.encoding.encode(text, disallowed_special=())
        if len(tokens) <= MAX_EMBEDDING_INPUT_TOKENS:
            return text
        self.truncated_count += 1
        # Discard a partial final UTF-8 codepoint, then verify re-tokenization.
        bounded = self.encoding.decode(tokens[:MAX_EMBEDDING_INPUT_TOKENS], errors="ignore")
        while len(self.encoding.encode(bounded, disallowed_special=())) > MAX_EMBEDDING_INPUT_TOKENS:
            bounded = bounded[:-1]
        return bounded

    def _embed_batch(self, batch: list[tuple[str, str]]) -> list[tuple[str, list[float]]]:
        client = getattr(self.clients, "client", None)
        if client is None:
            from openai import OpenAI
            client = OpenAI()
            self.clients.client = client
        response = client.embeddings.create(
            model=self.model, input=[text for _, text in batch]
        )
        if len(response.data) != len(batch):
            raise ValueError("Embedding response length mismatch")
        indices = [item.index for item in response.data]
        if sorted(indices) != list(range(len(batch))):
            raise ValueError("Embedding response indices are invalid")
        return [(batch[item.index][0], unit(item.embedding)) for item in response.data]

    def get(self, texts: list[str]) -> list[list[float]]:
        texts = [self._input_text(text) for text in texts]
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        cached = {}
        if self.db is not None:
            for start in range(0, len(keys), 900):
                group = keys[start:start + 900]
                if group:
                    placeholders = ",".join("?" for _ in group)
                    rows = self.db.execute(
                        f"SELECT text_hash, vector FROM embeddings WHERE model=? AND text_hash IN ({placeholders})",
                        [self.model, *group],
                    )
                    cached.update((key, json.loads(vector)) for key, vector in rows)
        missing = {key: text for key, text in zip(keys, texts) if key not in cached}
        if missing and self.dry_run:
            raise RuntimeError(f"Embedding cache lacks {len(missing)} texts; set OPENAI_API_KEY and omit --dry-run")
        if missing:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is required for uncached embeddings")
            items = list(missing.items())
            futures = [self.executor.submit(self._embed_batch, items[start:start + 128])
                       for start in range(0, len(items), 128)]
            for future in as_completed(futures):
                for key, vector in future.result():
                    cached[key] = vector
                    if self.db is not None:
                        self.db.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                                        (self.model, key, json.dumps(vector)))
                    self.new_count += 1
                if self.db is not None:
                    self.db.commit()
        return [cached[key] for key in keys]

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        if self.db is not None:
            self.db.close()


def index_only(query, rows, document_ids, embeddings, *, key_k):
    if key_k < 0:
        raise ValueError("key_k must be nonnegative")
    if not rows or key_k == 0:
        return [], []
    texts = [str(row["canonical_entity"]) for row in rows]
    key_vectors = embeddings.get(texts)
    query_vector = embeddings.get([query])[0]
    selected = sorted(range(len(rows)), key=lambda i: (-dot(query_vector, key_vectors[i]), i))[:key_k]
    scores = {}
    n = len(document_ids)
    for i in selected:
        postings = rows[i].get("postings") or []
        idf = math.log((n + 1) / (len(postings) + 1)) + 1
        for posting in postings:
            doc = posting["document_id"]
            scores[doc] = scores.get(doc, 0.0) + idf
    order = {doc: i for i, doc in enumerate(document_ids)}
    ranked = sorted(scores, key=lambda doc: (-scores[doc], order[doc]))
    return ranked, [rows[i]["entity_id"] for i in selected]


def llm_centroid(positive_ids, rows, documents, embeddings):
    by_id = {row["entity_id"]: row for row in rows}
    positive = list(dict.fromkeys(str(value) for value in positive_ids))
    if not positive:
        return []
    missing = set(positive) - set(by_id)
    if missing:
        raise ValueError(f"Unknown positive keys: {sorted(missing)}")
    key_vectors = embeddings.get([str(by_id[key]["canonical_entity"]) for key in positive])
    centroid = unit([sum(vector[i] for vector in key_vectors) / len(key_vectors)
                     for i in range(len(key_vectors[0]))])
    doc_vectors = embeddings.get([document_text(doc) for doc in documents])
    return sorted(range(len(documents)), key=lambda i: (-dot(centroid, doc_vectors[i]), i))


def document_text(document):
    return "\n".join([str(document.get("date") or ""),
                      *[str(text) for text in document.get("user_utterances") or []]])


def run_index_only(args, benchmark: str, root: Path) -> None:
    """Update just Index only, preserving saved centroid and RepeatMem results."""
    result_path = args.output / benchmark / "results.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"Run the full experiment first: {result_path}")
    prior = read(result_path)
    if (prior.get("schema_version") != SCHEMA or prior.get("benchmark") != benchmark
            or prior.get("embedding_model") != args.embedding_model
            or prior.get("top_k") != args.top_k):
        raise ValueError(f"Existing results are incompatible: {result_path}")
    comparison_path = root / "comparison" / SELECTION_ARCHIVE / "retrieval.json"
    mapping_path = root / "prepared" / "mapping.json"
    evaluation_path = root / "retrieval-evaluation" / SELECTION_ARCHIVE / "retrieval.json"
    expected_hashes = prior.get("input_sha256") or {}
    for label, path in (("comparison", comparison_path), ("mapping", mapping_path),
                        ("evaluation", evaluation_path)):
        if expected_hashes.get(label) != digest(path):
            raise ValueError(f"Input changed since existing results: {path}")
    comparison, mapping, evaluation = map(read, (comparison_path, mapping_path, evaluation_path))
    prior_records = {row["question_id"]: row for row in prior["records"]}
    oracle_by_question = {row["question_id"]: row["conditions"]["baseline"]["oracle_session_ids"]
                          for row in evaluation["records"]}
    if (len(prior_records) != len(comparison["records"])
            or set(prior_records) != {row["question_id"] for row in comparison["records"]}):
        raise ValueError("Existing results do not cover every comparison question")
    cache_path = args.output / "embedding-cache.sqlite3" if args.sqlite_cache else None
    embeddings = Embeddings(cache_path, args.embedding_model, args.dry_run, args.workers)
    results = []
    for rec in tqdm(comparison["records"], desc=f"Index only ({benchmark})", unit="query"):
        qid, cid = rec["question_id"], rec["corpus_id"]
        previous = prior_records[qid]
        if (previous["corpus_id"] != cid or previous["query"] != rec["query"]
                or previous["oracle_session_ids"] != oracle_by_question[qid]):
            raise ValueError(f"Existing question data changed: {qid}")
        rows = read(root / "index-build" / cid / "inverted_index.json")["entities"]
        mapped = mapping["corpora"][cid]["documents"]
        document_ids = [doc["document_id"] for doc in mapped]
        original = {doc["document_id"]: doc["original_session_id"] for doc in mapped}
        selection = read(root / "comparison" / SELECTION_ARCHIVE / "selections" / f"{qid}.json")
        selected = list(dict.fromkeys(
            selection.get("referenced_entity_ids") or selection.get("selected_entity_ids") or []
        ))
        key_docs, retrieved_keys = index_only(
            rec["query"], rows, document_ids, embeddings, key_k=len(selected)
        )
        ranking = list(dict.fromkeys(original[doc] for doc in key_docs))[:args.top_k]
        conditions = dict(previous["conditions"])
        conditions["index_only"] = {
            "ranked_ids": ranking,
            "metrics": metrics_at_k(ranking, oracle_by_question[qid], args.top_k),
        }
        results.append({**previous, "index_only_key_budget": len(selected),
                        "retrieved_key_ids": retrieved_keys, "conditions": conditions})
    scored = [row["conditions"]["index_only"]["metrics"] for row in results
              if row["oracle_session_ids"]]
    index_summary = {
        metric: sum(float(row[metric]) for row in scored) / len(scored) if scored else None
        for metric in ("recall_at_k", "ndcg_at_k", "full_coverage_at_k")
    }
    payload = {**prior, "created_at": datetime.now(timezone.utc).isoformat(),
               "index_only_key_budget_policy": "match_repeatmem_referenced_key_count",
               "index_only_recompute": {
                   "sqlite_cache": args.sqlite_cache,
                   "new_embedding_count": embeddings.new_count,
                   "truncated_input_count": embeddings.truncated_count,
               },
               "summary": {**prior["summary"], "index_only": index_summary},
               "records": results}
    write(result_path, payload)
    embeddings.close()
    print(f"Updated Index only in {result_path}")


def run(args, benchmark: str, root: Path):
    root = root.resolve()
    if args.only_index_only:
        run_index_only(args, benchmark, root)
        return
    comparison_path = root / "comparison" / SELECTION_ARCHIVE / "retrieval.json"
    mapping_path = root / "prepared" / "mapping.json"
    corpus_path = root / "prepared" / "safe-corpus.json"
    evaluation_path = root / "retrieval-evaluation" / SELECTION_ARCHIVE / "retrieval.json"
    for path in (comparison_path, mapping_path, corpus_path, evaluation_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    comparison, mapping, corpus, evaluation = map(read, (comparison_path, mapping_path, corpus_path, evaluation_path))
    if comparison["schema_version"] != "repeatmem.comparison-retrieval.v1":
        raise ValueError("Unexpected comparison schema")
    if comparison["dataset_sha256"] != evaluation["dataset_sha256"]:
        raise ValueError("Comparison and oracle dataset hashes differ")
    evaluated = {row["question_id"]: row for row in evaluation["records"]}
    oracles = {qid: row["conditions"]["baseline"]["oracle_session_ids"]
               for qid, row in evaluated.items()}
    cache_path = args.output / "embedding-cache.sqlite3" if args.sqlite_cache else None
    embeddings = Embeddings(cache_path, args.embedding_model,
                            args.dry_run, args.workers)
    results = []
    records = comparison["records"][:args.limit]
    for rec in tqdm(records, desc=f"Index-only / LLM-centroid / RepeatMem ({benchmark})", unit="query"):
        qid = rec["question_id"]
        cid = rec["corpus_id"]
        index_path = root / "index-build" / cid / "inverted_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(index_path)
        rows = read(index_path)["entities"]
        docs = corpus["corpora"][cid]
        document_ids = [doc["document_id"] for doc in docs]
        original = {doc["document_id"]: doc["original_session_id"]
                    for doc in mapping["corpora"][cid]["documents"]}
        if set(document_ids) != set(original):
            raise ValueError(f"Corpus/mapping mismatch: {cid}")
        trace = rec["conditions"]["baseline_repeatmem"]["retrieval"]
        selection_path = root / "comparison" / SELECTION_ARCHIVE / "selections" / f"{qid}.json"
        if not selection_path.is_file():
            raise FileNotFoundError(selection_path)
        selection = read(selection_path)
        selected_key_ids = list(dict.fromkeys(
            selection.get("referenced_entity_ids") or selection.get("selected_entity_ids") or []
        ))
        key_budget = len(selected_key_ids)
        key_docs, retrieved_keys = index_only(
            rec["query"], rows, document_ids, embeddings, key_k=key_budget
        )
        centroid_indices = llm_centroid(selection.get("positive_entity_ids") or [], rows, docs, embeddings)
        signals = {
            "index_only": [original[doc] for doc in key_docs],
            "llm_centroid": [original[document_ids[i]] for i in centroid_indices],
            "repeatmem": list(trace["repeatmem_linked_document_ids"]),
        }
        conditions = {}
        for name, ranking in signals.items():
            signal = list(dict.fromkeys(ranking))[:args.top_k]
            conditions[name] = {"ranked_ids": signal,
                                "metrics": metrics_at_k(signal, oracles[qid], args.top_k)}
        results.append({"question_id": qid, "corpus_id": cid, "query": rec["query"],
                        "oracle_session_ids": oracles[qid],
                        "index_only_key_budget": key_budget,
                        "retrieved_key_ids": retrieved_keys,
                        "llm_positive_key_ids": selection.get("positive_entity_ids") or [],
                        "conditions": conditions})
    def average(name):
        values = [r["conditions"][name]["metrics"] for r in results
                  if r["oracle_session_ids"]]
        return {metric: sum(float(v[metric]) for v in values) / len(values)
                if values else None
                for metric in ("recall_at_k", "ndcg_at_k", "full_coverage_at_k")}

    summary = {name: average(name)
               for name in ("index_only", "llm_centroid", "repeatmem")}
    payload = {"schema_version": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
               "benchmark": benchmark,
               "selection_archive": SELECTION_ARCHIVE, "embedding_model": args.embedding_model,
               "embedding_workers": args.workers,
               "sqlite_cache": args.sqlite_cache,
               "index_only_key_budget_policy": "match_repeatmem_referenced_key_count",
               "top_k": args.top_k, "query_count": len(results),
               "scored_query_count": sum(bool(r["oracle_session_ids"]) for r in results),
               "new_embedding_count": embeddings.new_count,
               "embedding_input_token_limit": MAX_EMBEDDING_INPUT_TOKENS,
               "embedding_truncated_input_count": embeddings.truncated_count,
               "embedding_truncation_method": "tiktoken" if embeddings.encoding else "utf8_byte_fallback",
               "input_sha256": {"comparison": digest(comparison_path), "mapping": digest(mapping_path),
                                "safe_corpus": digest(corpus_path), "evaluation": digest(evaluation_path)},
               "summary": summary, "records": results}
    result_path = args.output / benchmark / "results.json"
    write(result_path, payload)
    embeddings.close()
    print(f"Standalone scope retrieval ({benchmark}):")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {result_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("all", *BENCHMARK_ROOTS), default="all")
    parser.add_argument("--artifact-root", type=Path,
                        help="Custom artifact root; requires one --benchmark")
    parser.add_argument("--output", type=Path,
                        help="Defaults to data/gain-analysis; writes <benchmark>/results.json")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    parser.add_argument("--workers", type=int, default=32,
                        help="Concurrent embedding request batches (default: 32)")
    parser.add_argument("--sqlite-cache", action=argparse.BooleanOptionalAction,
                        default=True, help="Persist and reuse embeddings in SQLite (default: on)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Use only embeddings already in cache")
    parser.add_argument("--only-index-only", action="store_true",
                        help="Recompute Index only; preserve saved LLM centroid and RepeatMem results")
    args = parser.parse_args()
    if args.top_k <= 0 or args.workers <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--top-k, --workers, and --limit must be positive")
    if args.dry_run and not args.sqlite_cache:
        parser.error("--dry-run requires --sqlite-cache")
    if args.only_index_only and args.limit is not None:
        parser.error("--only-index-only updates all saved questions; omit --limit")
    if args.artifact_root and args.benchmark == "all":
        parser.error("--artifact-root requires a single --benchmark")
    if args.output is None:
        args.output = REPO_ROOT / "data/gain-analysis"
    artifact_base = REPO_ROOT / "data/artifacts(20261001, main-data, nano-and-mini)"
    for benchmark in (BENCHMARK_ROOTS if args.benchmark == "all" else (args.benchmark,)):
        root = args.artifact_root or artifact_base / BENCHMARK_ROOTS[benchmark]
        run(args, benchmark, root)


if __name__ == "__main__":
    main()
