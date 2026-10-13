#!/usr/bin/env bash
# Measure persisted memory indexes only, excluding datasets, retrieval outputs,
# construction caches, and telemetry. File sizes are apparent bytes (stat),
# reported in MiB (1 MiB = 1,048,576 bytes).
#
# Usage:
#   bash bash/measure_memory_storage.sh
#   bash bash/measure_memory_storage.sh longmemeval
#   bash bash/measure_memory_storage.sh membench --files
#   bash bash/measure_memory_storage.sh --artifacts-root /path/to/artifacts

set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-python3}"

"$RM_PY" - "$RM_ROOT/artifacts" "$@" <<'PY'
from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys

signal.signal(signal.SIGPIPE, signal.SIG_DFL)


parser = argparse.ArgumentParser(description="Measure persisted memory index files.")
parser.add_argument(
    "dataset", nargs="*", choices=("longmemeval", "membench", "beam"),
    help="Datasets to report (default: all three).",
)
parser.add_argument(
    "--artifacts-root", type=Path, help="Override the default repository artifacts directory."
)
parser.add_argument(
    "--files", action="store_true", help="Print every included file and its byte size."
)
args = parser.parse_args(sys.argv[2:])
root = (args.artifacts_root or Path(sys.argv[1])).resolve()
datasets = args.dataset or ("longmemeval", "membench", "beam")


def contained_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file())
    return sorted(files)


def native_state(baseline: str, exp: Path) -> list[Path] | None:
    if baseline == "a_mem":
        state = exp / "a_mem_state.json"
        marker = exp / "a_mem_ready.txt"
        return [state, marker] if state.is_file() and marker.is_file() else None
    if baseline == "mem0":
        source_map = exp / "mem0_source_map.json"
        runtime = exp / "mem0_runtime"
        qdrant = runtime / "qdrant" / "collection"
        ready = (
            source_map.is_file()
            and (runtime / "history.db").is_file()
            and any(qdrant.glob("*/storage.sqlite"))
        )
        return [source_map, runtime] if ready else None
    marker = exp / "lightmem_ready.txt"
    data = exp / "lightmem_data"
    ready = marker.is_file() and any(
        (data / "qdrant" / "collection").glob("*/storage.sqlite")
    )
    return [marker, data] if ready else None


print("Scope: index/state files only; incomplete native contexts excluded.")
print("A-Mem: a_mem_state.json + a_mem_ready.txt")
print("Mem0: mem0_source_map.json + all files under mem0_runtime/")
print("LightMem: lightmem_ready.txt + all files under lightmem_data/")
print("RepeatMem: repeatmem-index.json")
print(f"Artifacts root: {root}")
print(f"{'dataset':<13} {'method':<10} {'ready/total':>11} {'bytes':>14} {'MiB':>11}")

for dataset in datasets:
    dataset_root = root / dataset
    if not dataset_root.is_dir():
        print(f"Missing dataset directory: {dataset_root}", file=sys.stderr)
        sys.exit(1)
    for method in ("repeatmem", "a_mem", "lightmem", "mem0"):
        if method == "repeatmem":
            index = dataset_root / "repeatmem-index.json"
            if not index.is_file():
                print(f"Missing RepeatMem index: {index}", file=sys.stderr)
                sys.exit(1)
            files = [index]
            contexts = "-"
        else:
            agents = dataset_root / "baseline" / method / "native" / "agents"
            exps = sorted(agents.glob("*/exp_*"))
            if not exps:
                print(f"No native index contexts: {agents}", file=sys.stderr)
                sys.exit(1)
            files = []
            ready_count = 0
            for exp in exps:
                paths = native_state(method, exp)
                if paths is not None:
                    ready_count += 1
                    files.extend(contained_files(paths))
            contexts = f"{ready_count}/{len(exps)}"
        size = sum(path.stat().st_size for path in files)
        print(f"{dataset:<13} {method:<10} {contexts:>11} {size:>14,} {size / 2**20:>11.2f}")
        if args.files:
            for path in files:
                print(f"  {path.stat().st_size:>14,}  {path}")
PY
