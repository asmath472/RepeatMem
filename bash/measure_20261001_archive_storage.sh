#!/usr/bin/env bash
# Measure persisted memory state in the 2026-10-01 archive. By default, only
# files inside this archive are counted. Sizes are apparent bytes, not disk blocks.
#
# Usage:
#   bash bash/measure_20261001_archive_storage.sh
#   bash bash/measure_20261001_archive_storage.sh --files
#   bash bash/measure_20261001_archive_storage.sh --include-external
#   ARCHIVE_ROOT=/path/to/archive bash bash/measure_20261001_archive_storage.sh

set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE_ROOT="${ARCHIVE_ROOT:-$RM_ROOT/data/artifacts(20261001, main-data, nano-and-mini)}"
RM_PY="${RM_PY:-python3}"

"$RM_PY" - "$ARCHIVE_ROOT" "$@" <<'PY'
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import signal
import sys

signal.signal(signal.SIGPIPE, signal.SIG_DFL)

parser = argparse.ArgumentParser(description="Measure memory state in the 2026-10-01 archive.")
parser.add_argument("--files", action="store_true", help="List every file included in each total.")
parser.add_argument(
    "--include-external", action="store_true",
    help="Also measure LongMemEval native indexes referenced outside the archive.",
)
args = parser.parse_args(sys.argv[2:])
archive = Path(sys.argv[1]).resolve()
if not archive.is_dir():
    parser.error(f"Archive directory does not exist: {archive}")


def all_files(paths: list[Path]) -> list[Path]:
    result = []
    for path in paths:
        if path.is_file():
            result.append(path)
        elif path.is_dir():
            result.extend(p for p in path.rglob("*") if p.is_file())
    return sorted(result)


def state_paths(method: str, exp: Path) -> list[Path] | None:
    if method == "a_mem":
        paths = [exp / "a_mem_state.json", exp / "a_mem_ready.txt"]
        return paths if all(p.is_file() for p in paths) else None
    if method == "mem0":
        source = exp / "mem0_source_map.json"
        runtime = exp / "mem0_runtime"
        qdrant = runtime / "qdrant" / "collection"
        ready = (
            source.is_file() and (runtime / "history.db").is_file()
            and any(qdrant.glob("*/storage.sqlite"))
        )
        return [source, runtime] if ready else None
    marker = exp / "lightmem_ready.txt"
    data = exp / "lightmem_data"
    ready = marker.is_file() and any(
        (data / "qdrant" / "collection").glob("*/storage.sqlite")
    )
    return [marker, data] if ready else None


def print_measurement(method: str, label: str, files: list[Path], ready: int, total: int) -> None:
    size = sum(path.stat().st_size for path in files)
    print(f"  {method:<10} {ready:>4}/{total:<4} {size:>14,} bytes  {size / 2**20:>9.2f} MiB  {label}")
    if args.files:
        for path in files:
            print(f"    {path.stat().st_size:>14,}  {path}")


def measure_agents(method: str, agents: Path, label_prefix: str = "") -> bool:
    if not agents.is_dir():
        return False
    by_agent: dict[Path, list[Path]] = defaultdict(list)
    for exp in agents.rglob("exp_*"):
        if exp.is_dir():
            by_agent[exp.parent].append(exp)
    for agent, exps in sorted(by_agent.items()):
        files: list[Path] = []
        ready = 0
        for exp in sorted(exps):
            paths = state_paths(method, exp)
            if paths is not None:
                ready += 1
                files.extend(all_files(paths))
        print_measurement(method, label_prefix + agent.relative_to(agents).as_posix(), files, ready, len(exps))
    return bool(by_agent)


manifest_path = archive / "baseline_indexes" / "longmemeval_s" / "manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
run_indexes = sorted(archive.rglob("repeatmem-index.json"))
if not run_indexes:
    parser.error(f"No repeatmem-index.json files found under {archive}")

print(f"Archive: {archive}")
print("Scope: RepeatMem index and completed native memory state; no datasets, results, caches, or telemetry.")
print("A-Mem: a_mem_state.json + ready marker; Mem0: source map + mem0_runtime/;")
print("LightMem: ready marker + lightmem_data/. Separate agent configurations remain separate.")
for index in run_indexes:
    run = index.parent
    relative_run = run.relative_to(archive).as_posix()
    print(f"\n{relative_run}")
    print_measurement("repeatmem", "repeatmem-index.json", [index], 1, 1)
    for method in ("a_mem", "lightmem", "mem0"):
        agents = run / "baseline" / method / "native" / "agents"
        if measure_agents(method, agents):
            continue
        external = (
            manifest.get("baselines", {}).get(method, {}).get("index_root")
            if relative_run == "longmemeval" else None
        )
        if external:
            external_root = Path(external)
            if args.include_external and external_root.is_dir():
                exps = sorted(external_root.glob("exp_*"))
                files: list[Path] = []
                ready = 0
                for exp in exps:
                    paths = state_paths(method, exp)
                    if paths is not None:
                        ready += 1
                        files.extend(all_files(paths))
                print_measurement(method, f"EXTERNAL: {external_root}", files, ready, len(exps))
            else:
                print(f"  {method:<10} external index: {external_root}")
        else:
            print(f"  {method:<10} no native state in this run")
PY
