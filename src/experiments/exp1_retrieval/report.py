#!/usr/bin/env python3
"""Render saved retrieval evaluation JSON files as one benchmark comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BENCHMARKS = ("longmemeval", "beam", "membench")
BASELINES = (("lightmem", "LightMem"), ("a_mem", "A-Mem"), ("mem0", "Mem0"))


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def benchmark_for(path: Path, root: Path) -> str | None:
    relative = path.relative_to(root)
    for part in relative.parts:
        if part in BENCHMARKS:
            return part
    return None


def format_value(value: Any) -> str:
    return "-" if value is None else f"{100.0 * float(value):.2f}"


def metric_values(summary: dict[str, Any], k: int) -> list[str]:
    return [
        format_value(summary.get(f"mean_recall_at_{k}")),
        format_value(summary.get(f"mean_precision_at_{k}")),
        format_value(summary.get(f"mean_f1_at_{k}")),
        format_value(summary.get(f"mean_ndcg_at_{k}")),
        format_value(summary.get(f"mean_full_coverage_at_{k}")),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Render retrieval tables for one or more k values.")
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, help="Defaults to <artifacts-root>/retrieval-evaluation/summary.md")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    args = parser.parse_args()
    ks = sorted(set(args.k))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("All --k values must be positive.")
    root = args.artifacts_root.expanduser().resolve()
    paths = sorted(root.glob("**/retrieval-evaluation/*/retrieval.json"))
    results: dict[tuple[str, str], Path] = {}
    for path in paths:
        benchmark = benchmark_for(path, root)
        if benchmark is None:
            continue
        baseline = path.parent.name
        key = (benchmark, baseline)
        if key in results:
            raise ValueError(
                f"Multiple {benchmark}/{baseline} evaluations found: {results[key]} and {path}. "
                "Keep one run under artifacts or render it from a separate artifacts root."
            )
        results[key] = path

    lines = ["# Retrieval evaluation (%)", ""]
    for k in ks:
        lines.extend([
            f"## k = {k}",
            "",
            "| Method | LongMemEval |  |  |  |  | BEAM |  |  |  |  | MemBench |  |  |  |  |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"|  | R@{k} | P@{k} | F1@{k} | nDCG@{k} | FC@{k} | R@{k} | P@{k} | F1@{k} | nDCG@{k} | FC@{k} | R@{k} | P@{k} | F1@{k} | nDCG@{k} | FC@{k} |",
        ])
        for baseline, label in BASELINES:
            payloads = {}
            for benchmark in BENCHMARKS:
                path = results.get((benchmark, baseline))
                payloads[benchmark] = load_json(path) if path else None
            for condition, row_label in (("baseline", label), ("baseline_repeatmem", "+ RepeatMem (ours)")):
                values = []
                for benchmark in BENCHMARKS:
                    payload = payloads[benchmark]
                    values.extend(metric_values(payload["summary"][condition], k) if payload else ["-"] * 5)
                lines.append("| " + row_label + " | " + " | ".join(values) + " |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    output = (args.output or root / "retrieval-evaluation" / "summary.md").expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved table: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
