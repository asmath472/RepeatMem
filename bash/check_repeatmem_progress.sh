#!/usr/bin/env bash
# Show live progress for the RepeatMem index construction stage.
#
# Usage:
#   bash bash/check_repeatmem_progress.sh
#   OUT=/path/to/output bash bash/check_repeatmem_progress.sh

set -euo pipefail

RM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RM_PY="${RM_PY:-/mnt/disk1/shan/miniconda3/envs/memory-bench/bin/python}"
OUT="${OUT:-$RM_ROOT/artifacts/longmemeval}"

[[ -x "$RM_PY" ]] || { echo "Python executable is missing or not executable: $RM_PY" >&2; exit 1; }
[[ -f "$OUT/prepared/safe-corpus.json" ]] || {
  echo "Prepared corpus not found: $OUT/prepared/safe-corpus.json" >&2
  exit 1
}

PYTHONPATH="$RM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$RM_PY" - "$OUT" <<'PY'
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import sys
import time

from methods.memconstruct.openie import OPENIE_PROTOCOL, session_chunks


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def matching_processes(artifact_root: Path) -> list[tuple[int, int, str]]:
    """Return (pid, elapsed seconds, state) for this output's build process."""
    matches = []
    target = artifact_root.resolve()
    try:
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    except (OSError, ValueError):
        return matches

    for proc_dir in Path("/proc").glob("[0-9]*"):
        try:
            args = [part.decode() for part in (proc_dir / "cmdline").read_bytes().split(b"\0") if part]
            if "build-index" not in args or "--artifact-root" not in args:
                continue
            option = args.index("--artifact-root")
            if option + 1 >= len(args) or Path(args[option + 1]).resolve() != target:
                continue
            stat = (proc_dir / "stat").read_text()
            after_name = stat[stat.rfind(")") + 2 :].split()
            state = after_name[0]
            start_ticks = int(after_name[19])
            elapsed = round(uptime - start_ticks / ticks)
            matches.append((int(proc_dir.name), elapsed, state))
        except (FileNotFoundError, PermissionError, OSError, ValueError, UnicodeDecodeError):
            continue
    return matches


out = Path(sys.argv[1]).resolve()
safe_corpus = json.loads((out / "prepared" / "safe-corpus.json").read_text())
corpora = safe_corpus["corpora"]
artifact_root = out / "index-build"

rows = []
for position, (corpus_id, documents) in enumerate(corpora.items(), 1):
    expected = sum(len(session_chunks(document, 12_000)) for document in documents)
    corpus_root = artifact_root / corpus_id
    ner_root = corpus_root / "ner"
    ner = len(list(ner_root.glob("chunk_*.json"))) if ner_root.is_dir() else 0
    report = corpus_root / "build_report.json"
    complete = False
    if report.is_file():
        try:
            report_payload = json.loads(report.read_text())
            complete = (
                report_payload.get("key_generation_protocol") == OPENIE_PROTOCOL
                and report_payload.get("triple_calls") == 0
            )
        except (OSError, json.JSONDecodeError):
            pass
    rows.append(
        {
            "position": position,
            "id": corpus_id,
            "expected": expected,
            "ner": min(ner, expected),
            "complete": complete,
            "completed_at": report.stat().st_mtime if complete else None,
        }
    )

total_corpora = len(rows)
complete_rows = [row for row in rows if row["complete"]]
active_rows = [
    row for row in rows
    if row["ner"] and not row["complete"]
]
total_work = sum(row["expected"] for row in rows)
done_work = sum(
    row["expected"]
    if row["complete"]
    else row["ner"]
    for row in rows
)
progress = 100 * done_work / total_work if total_work else 100.0
processes = matching_processes(artifact_root)
index = out / "repeatmem-index.json"
current_index = False
if index.is_file():
    try:
        index_payload = json.loads(index.read_text())
        current_index = (
            (index_payload.get("construction_policy") or {}).get(
                "key_generation_protocol"
            ) == OPENIE_PROTOCOL
        )
    except (OSError, json.JSONDecodeError):
        pass

now = time.time()
stamp = dt.datetime.fromtimestamp(now).astimezone()
print(f"RepeatMem progress at {stamp:%Y-%m-%d %H:%M:%S %Z}")
if processes:
    process_text = ", ".join(
        f"PID {pid} ({state}, elapsed {format_duration(elapsed)})"
        for pid, elapsed, state in processes
    )
    print(f"State: running - {process_text}")
elif current_index:
    print("State: RepeatMem index complete")
else:
    print("State: no matching build process (incomplete or stopped)")

print(
    f"Corpora: {len(complete_rows)}/{total_corpora} complete "
    f"({100 * len(complete_rows) / total_corpora:.2f}%)"
)
print(f"NER key stage: {done_work}/{total_work} complete ({progress:.2f}%)")
for row in active_rows:
    print(
        f"Current: {row['position']}/{total_corpora} {row['id']} - "
        f"NER keys {row['ner']}/{row['expected']}"
    )

# Estimate throughput from the most recent completed corpora. This remains useful
# after a restart because it does not divide old cached work by the new PID's age.
recent = complete_rows[-21:]
rate = 0.0
if len(recent) >= 2:
    interval = recent[-1]["completed_at"] - recent[0]["completed_at"]
    interval_work = sum(row["expected"] for row in recent[1:])
    if interval > 0:
        rate = interval_work / interval
elif processes:
    elapsed = max(item[1] for item in processes)
    if elapsed > 0:
        started_at = now - elapsed
        new_work = 0
        for row in rows:
            stage_root = artifact_root / row["id"] / "ner"
            if stage_root.is_dir():
                new_work += sum(
                    path.stat().st_mtime >= started_at
                    for path in stage_root.glob("chunk_*.json")
                )
        rate = new_work / elapsed

remaining_work = max(0, total_work - done_work)
if remaining_work == 0:
    print("Estimated remaining: 00:00:00")
elif rate > 0 and processes:
    eta_seconds = remaining_work / rate
    finish = dt.datetime.fromtimestamp(now + eta_seconds).astimezone()
    print(f"Estimated remaining: {format_duration(eta_seconds)}")
    print(f"Estimated RepeatMem finish: {finish:%Y-%m-%d %H:%M:%S %Z}")
    print("ETA basis: throughput of the 20 most recently completed corpora")
else:
    print("Estimated remaining: unavailable")

print(f"Final index: {index if current_index else 'pending'}")
PY
