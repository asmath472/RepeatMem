#!/usr/bin/env python3
"""Download an OpenAI Batch result and join it to its downstream-QA manifest."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def as_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return dict(value)


def answer_text(batch_line: dict[str, Any]) -> str | None:
    body = ((batch_line.get("response") or {}).get("body") or {})
    choices = body.get("choices") or []
    if not choices:
        return None
    content = ((choices[0].get("message") or {}).get("content"))
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return None


def parse_output(text: str, manifest: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
    by_id = {str(row["custom_id"]): row for row in manifest.get("records") or []}
    output_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    records = []
    seen = set()
    for row in output_rows:
        custom_id = str(row.get("custom_id") or "")
        if custom_id not in by_id:
            raise ValueError(f"Batch output custom_id is absent from manifest: {custom_id}")
        if custom_id in seen:
            raise ValueError(f"Duplicate Batch output custom_id: {custom_id}")
        seen.add(custom_id)
        metadata = by_id[custom_id]
        records.append({
            **metadata,
            "status_code": (row.get("response") or {}).get("status_code"),
            "request_id": (row.get("response") or {}).get("request_id"),
            "prediction": answer_text(row),
            "error": row.get("error"),
            "raw_response": row.get("response"),
        })
    for custom_id, metadata in by_id.items():
        if custom_id not in seen:
            records.append({**metadata, "status_code": None, "request_id": None, "prediction": None, "error": {"message": "No output row returned for this request."}, "raw_response": None})
    return {
        "schema_version": "repeatmem.downstreamqa-answers.v1",
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "batch_id": batch.get("id"),
        "batch_status": batch.get("status"),
        "model": manifest.get("model"),
        "manifest": manifest.get("request_file"),
        "request_count": len(records),
        "completed_count": sum(row["prediction"] is not None for row in records),
        "failed_count": sum(row["error"] is not None for row in records),
        "records": records,
    }


def download_file(client: Any, file_id: str, path: Path) -> str:
    content = client.files.content(file_id).read()
    if isinstance(content, str):
        content = content.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return content.decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a completed OpenAI Batch and materialize downstream-QA answers.")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, help="Defaults to the manifest directory.")
    args = parser.parse_args()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the OpenAI Python SDK to download Batch results.") from exc
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before downloading Batch results.")

    manifest_path = args.manifest.expanduser().resolve()
    manifest = load_json(manifest_path)
    if manifest.get("schema_version") != "repeatmem.downstreamqa-batch-manifest.v1":
        raise ValueError("Unsupported Batch manifest schema.")
    output_root = (args.output_root or manifest_path.parent).expanduser().resolve()
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    batch = as_dict(client.batches.retrieve(args.batch_id))
    write_json(output_root / "batch-status.json", batch)

    result: dict[str, Any] = {"batch_id": args.batch_id, "status": batch.get("status"), "output_root": str(output_root)}
    output_file_id = batch.get("output_file_id")
    if output_file_id:
        output_text = download_file(client, str(output_file_id), output_root / "batch-output.jsonl")
        answers = parse_output(output_text, manifest, batch)
        write_json(output_root / "answers.json", answers)
        result.update({"output_file": str(output_root / "batch-output.jsonl"), "answers": str(output_root / "answers.json"), "completed": answers["completed_count"], "failed": answers["failed_count"]})
    error_file_id = batch.get("error_file_id")
    if error_file_id:
        download_file(client, str(error_file_id), output_root / "batch-errors.jsonl")
        result["error_file"] = str(output_root / "batch-errors.jsonl")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
