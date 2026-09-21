#!/usr/bin/env python3
"""Normalize a supported benchmark for the shared RepeatMem pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .benchmark_data import load_beam, load_membench, write_normalized


DEFAULT_ROOT = Path("/mnt/disk1/shan/AgentMemoryBench")


def _csv(value: str | None) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--benchmark", choices=("membench", "beam"), required=True)
    result.add_argument("--input", type=Path)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--limit", type=int, default=0)
    result.add_argument("--agent-view", default="FirstAgent")
    result.add_argument("--slice", default="simple")
    result.add_argument("--branches", default="")
    result.add_argument("--beam-scale", default="1M")
    result.add_argument("--conversation-ids", default="")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.limit < 0:
        raise SystemExit("--limit must be nonnegative")
    limit = args.limit or None
    if args.benchmark == "membench":
        source = args.input or (
            DEFAULT_ROOT / "Membench" / "MemData" / args.agent_view / f"{args.slice}.json"
        )
        entries = load_membench(
            source,
            agent_view=args.agent_view,
            slice_name=args.slice,
            branches=_csv(args.branches),
            limit=limit,
        )
    else:
        source = args.input or (DEFAULT_ROOT / "BEAM")
        entries = load_beam(
            source,
            scale=args.beam_scale,
            conversation_ids=_csv(args.conversation_ids),
            limit=limit,
        )
    summary = {
        "benchmark": args.benchmark,
        "source": str(Path(source).expanduser().resolve()),
        **write_normalized(entries, args.output),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

