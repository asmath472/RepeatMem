#!/usr/bin/env python3
"""Fuse saved gain-analysis rankings with archived native AML rankings.

This stage reads results.json from main.py and performs no embedding calls.
It applies the same equal-weight RRF implementation used by RepeatMem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm

SRC_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.exp1_retrieval.evaluate import metrics_at_k
from methods.meminference.fusion_algorithms import reciprocal_rank_fusion


BENCHMARK_ROOTS = {
    "longmemeval": "longmemeval",
    "beam": "beam/100K-all",
    "membench": "membench/smoke-aggregative",
}
BASELINES = ("a_mem", "mem0", "lightmem")
CONDITIONS = ("index_only", "llm_centroid", "repeatmem")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_metrics(records: list[dict], condition: str) -> dict[str, float | None]:
    metrics = [record["conditions"][condition]["metrics"] for record in records
               if record["oracle_session_ids"]]
    return {key: sum(float(row[key]) for row in metrics) / len(metrics) if metrics else None
            for key in ("recall_at_k", "ndcg_at_k", "full_coverage_at_k")}


def fuse_one(*, benchmark: str, baseline: str, gain_path: Path,
             evaluation_path: Path, output_path: Path, kappa: float) -> None:
    gain = read(gain_path)
    evaluation = read(evaluation_path)
    if gain.get("schema_version") != "repeatmem.gain-analysis.v1":
        raise ValueError(f"Unexpected gain-analysis schema: {gain_path}")
    if gain.get("benchmark") != benchmark:
        raise ValueError(f"Benchmark mismatch: {gain_path}")
    native_by_question = {row["question_id"]: row["conditions"]["baseline"]
                          for row in evaluation["records"]}
    top_k = int(gain["top_k"])
    results = []
    for record in tqdm(gain["records"], desc=f"RRF ({benchmark}, {baseline})", unit="query"):
        qid = record["question_id"]
        if qid not in native_by_question:
            raise ValueError(f"Missing native ranking: {qid}")
        source = native_by_question[qid]
        oracle = record["oracle_session_ids"]
        if set(oracle) != set(source["oracle_session_ids"]):
            raise ValueError(f"Oracle mismatch: {qid}")
        native = list(dict.fromkeys(source["ranked_document_ids"]))
        budget = min(top_k, len(native))
        conditions = {
            "native": {"ranked_ids": native[:budget],
                       "metrics": metrics_at_k(native[:budget], oracle, top_k)}
        }
        for name in CONDITIONS:
            scope = record["conditions"][name]["ranked_ids"]
            fused, _ = reciprocal_rank_fusion(native, scope, kappa=kappa)
            ranking = fused[:budget]
            conditions[name] = {"ranked_ids": ranking,
                                "metrics": metrics_at_k(ranking, oracle, top_k)}
        results.append({"question_id": qid, "corpus_id": record["corpus_id"],
                        "oracle_session_ids": oracle, "budget": budget,
                        "conditions": conditions})
    payload = {
        "schema_version": "repeatmem.gain-analysis-fusion.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": benchmark,
        "native_baseline": baseline,
        "fusion": "equal_weight_rrf_v1",
        "rrf_kappa": kappa,
        "top_k": top_k,
        "query_count": len(results),
        "scored_query_count": sum(bool(row["oracle_session_ids"]) for row in results),
        "gain_results": str(gain_path.resolve()),
        "gain_results_sha256": sha256(gain_path),
        "native_evaluation": str(evaluation_path.resolve()),
        "native_evaluation_sha256": sha256(evaluation_path),
        "summary": {name: mean_metrics(results, name)
                    for name in ("native", *CONDITIONS)},
        "records": results,
    }
    write(output_path, payload)
    print(f"Wrote {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("all", *BENCHMARK_ROOTS), default="all")
    parser.add_argument("--baseline", choices=("all", *BASELINES), default="all")
    parser.add_argument("--gain-output", type=Path, default=REPO_ROOT / "data/gain-analysis",
                        help="Directory containing <benchmark>/results.json")
    parser.add_argument("--artifact-base", type=Path,
                        default=REPO_ROOT / "data/artifacts(20261001, main-data, nano-and-mini)")
    parser.add_argument("--kappa", type=float, default=60.0)
    args = parser.parse_args()
    if args.kappa < 0:
        parser.error("--kappa must be nonnegative")
    benchmarks = BENCHMARK_ROOTS if args.benchmark == "all" else (args.benchmark,)
    baselines = BASELINES if args.baseline == "all" else (args.baseline,)
    for benchmark in benchmarks:
        gain_path = args.gain_output / benchmark / "results.json"
        if not gain_path.is_file():
            raise FileNotFoundError(f"Run main.py first: {gain_path}")
        for baseline in baselines:
            root = args.artifact_base / BENCHMARK_ROOTS[benchmark]
            evaluation_path = root / "retrieval-evaluation" / baseline / "retrieval.json"
            output_path = args.gain_output / benchmark / "fusion" / f"{baseline}.json"
            fuse_one(benchmark=benchmark, baseline=baseline,
                     gain_path=gain_path, evaluation_path=evaluation_path,
                     output_path=output_path, kappa=args.kappa)


if __name__ == "__main__":
    main()
