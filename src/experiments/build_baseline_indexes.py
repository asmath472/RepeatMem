#!/usr/bin/env python3

"""Catalog or build LongMemEval indexes with MemoryData's native adapters.

The catalog stores only a configurable root plus paths relative to that root.
Moving the native indexes therefore requires changing one root in the next run,
instead of rewriting one absolute path for every LongMemEval question.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import json
import multiprocessing
import os
import sys
import time
import traceback
from multiprocessing.connection import wait as wait_for_connections
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .lightmem_compat import install_native_completion_compatibility

BASELINES = ("a_mem", "mem0", "lightmem")
AGENT_NAME_PARTS = {name: name for name in BASELINES}
_NATIVE_WORKER_STATE: dict[str, Any] = {}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_question_ids(dataset_path: Path) -> list[str]:
    payload = load_json(dataset_path)
    if not isinstance(payload, list):
        raise ValueError(f"LongMemEval dataset must be a JSON list: {dataset_path}")
    question_ids = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset item {index} is not an object")
        question_id = str(item.get("question_id", "")).strip()
        if not question_id:
            raise ValueError(f"Dataset item {index} has no question_id")
        question_ids.append(question_id)
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Dataset contains duplicate question_id values")
    return question_ids


def parse_assignments(values: Iterable[str], option: str) -> dict[str, Path]:
    assignments = {}
    for value in values:
        baseline, separator, raw_path = value.partition("=")
        baseline = baseline.strip()
        if not separator or baseline not in BASELINES or not raw_path.strip():
            raise ValueError(
                f"{option} must use BASELINE=/path with BASELINE in {BASELINES}: {value}"
            )
        if baseline in assignments:
            raise ValueError(f"Duplicate {option} for {baseline}")
        assignments[baseline] = Path(raw_path).expanduser().resolve()
    return assignments


def _valid_json_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        load_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return True


def inspect_native_index(baseline: str, index_dir: Path) -> dict[str, Any]:
    """Apply persistence checks for the corresponding native adapter."""
    if not index_dir.is_dir():
        return {"status": "missing", "files": []}

    if baseline == "a_mem":
        required = [index_dir / "a_mem_ready.txt", index_dir / "a_mem_state.json"]
        ready = required[0].is_file() and _valid_json_file(required[1])
        present = required
    elif baseline == "mem0":
        source_map = index_dir / "mem0_source_map.json"
        history = index_dir / "mem0_runtime" / "history.db"
        qdrant = sorted(
            (index_dir / "mem0_runtime/qdrant/collection").glob("*/storage.sqlite")
        )
        ready = (
            _valid_json_file(source_map)
            and history.is_file()
            and history.stat().st_size > 0
            and any(path.stat().st_size > 0 for path in qdrant)
        )
        present = [source_map, history, *qdrant]
    elif baseline == "lightmem":
        marker = index_dir / "lightmem_ready.txt"
        qdrant = sorted(
            (index_dir / "lightmem_data/qdrant/collection").glob("*/storage.sqlite")
        )
        ready = marker.is_file() and any(path.stat().st_size > 0 for path in qdrant)
        present = [marker, *qdrant]
    else:
        raise ValueError(f"Unsupported baseline: {baseline}")

    files = [path.relative_to(index_dir).as_posix() for path in present if path.exists()]
    return {"status": "ready" if ready else "incomplete", "files": files}


def validate_result_json(
    baseline: str, result_path: Path, question_ids: list[str]
) -> dict[str, Any]:
    payload = load_json(result_path)
    if not isinstance(payload, dict):
        raise ValueError(f"Result JSON must be an object: {result_path}")
    agent_config = payload.get("agent_config") or {}
    agent_name = str(agent_config.get("agent_name", "")).lower()
    if AGENT_NAME_PARTS[baseline] not in agent_name:
        raise ValueError(
            f"{result_path} contains agent {agent_name!r}, expected {baseline}"
        )

    completed_contexts = {}
    for record_number, record in enumerate(payload.get("data") or []):
        if not isinstance(record, dict):
            raise ValueError(f"Result record {record_number} is not an object")
        try:
            context_index = int(record.get("context_id"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Result record {record_number} has invalid context_id"
            ) from exc
        if context_index < 0 or context_index >= len(question_ids):
            raise ValueError(f"Result context_id is outside the dataset: {context_index}")
        question_id = str(record.get("question_id") or record.get("qa_pair_id") or "")
        if question_id != question_ids[context_index]:
            raise ValueError(
                f"Result/dataset mismatch at context {context_index}: "
                f"{question_id!r} != {question_ids[context_index]!r}"
            )
        if context_index in completed_contexts:
            raise ValueError(f"Duplicate result for context {context_index}")
        completed_contexts[context_index] = question_id

    dataset_config = payload.get("dataset_config") or {}
    return {
        "record_count": len(completed_contexts),
        "completed_context_indices": sorted(completed_contexts),
        "embedded_dataset_path": dataset_config.get("test_files"),
        "embedded_sub_dataset": dataset_config.get("sub_dataset"),
        "agent_name": agent_config.get("agent_name"),
        "model": agent_config.get("model"),
    }


def create_catalog(
    *,
    dataset_path: Path,
    index_roots: dict[str, Path],
    result_paths: dict[str, Path],
    output_path: Path,
) -> dict[str, Any]:
    question_ids = load_question_ids(dataset_path)
    baseline_payloads = {}

    for baseline, index_root in index_roots.items():
        entries = []
        counts = {"ready": 0, "missing": 0, "incomplete": 0}
        for context_index, question_id in enumerate(question_ids):
            relative_dir = Path(f"exp_{context_index}")
            inspection = inspect_native_index(baseline, index_root / relative_dir)
            counts[inspection["status"]] += 1
            entries.append(
                {
                    "context_index": context_index,
                    "question_id": question_id,
                    "index_dir": relative_dir.as_posix(),
                    **inspection,
                }
            )

        result_path = result_paths.get(baseline)
        result_summary = None
        if result_path is not None:
            if not result_path.is_file():
                raise FileNotFoundError(f"Result JSON not found: {result_path}")
            result_summary = {
                "path": str(result_path),
                **validate_result_json(baseline, result_path, question_ids),
            }

        baseline_payloads[baseline] = {
            "index_root": str(index_root),
            "counts": counts,
            "result": result_summary,
            "entries": entries,
        }

    payload = {
        "schema_version": 1,
        "created_at": utc_now(),
        "dataset": {
            "path": str(dataset_path),
            "sha256": file_sha256(dataset_path),
            "question_count": len(question_ids),
        },
        "path_policy": (
            "Each entry.index_dir is relative to its baseline.index_root. "
            "Change the root when the native index tree is moved."
        ),
        "baselines": baseline_payloads,
    }
    atomic_write_json(output_path, payload)
    return payload


def print_catalog_summary(payload: dict[str, Any], output_path: Path) -> None:
    print(f"Dataset questions: {payload['dataset']['question_count']}")
    for baseline, item in payload["baselines"].items():
        counts = item["counts"]
        print(
            f"{baseline}: ready={counts['ready']} missing={counts['missing']} "
            f"incomplete={counts['incomplete']}"
        )
    print(f"Manifest: {output_path}")


def _selected_indices(args: argparse.Namespace, total: int) -> list[int]:
    if args.indices:
        values = []
        for token in args.indices.split(","):
            try:
                value = int(token.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid context index: {token!r}") from exc
            if value < 0 or value >= total:
                raise ValueError(f"Context index outside [0, {total}): {value}")
            values.append(value)
        return sorted(set(values))
    start = max(0, args.start)
    end = total if args.end is None else min(total, args.end)
    if end < start:
        raise ValueError("--end must be greater than or equal to --start")
    return list(range(start, end))



class _OrdinaryTextEncoding:
    """Delegate to tiktoken while treating literal special-token text as data."""

    def __init__(self, encoding: Any) -> None:
        self._encoding = encoding

    def encode(self, text: str, *args: Any, **kwargs: Any) -> Any:
        if "allowed_special" not in kwargs and "disallowed_special" not in kwargs:
            kwargs["disallowed_special"] = ()
        return self._encoding.encode(text, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._encoding, name)


def _install_a_mem_embedding_compatibility(memorydata_root: Path) -> None:
    """Keep A-MEM embeddings exact when source text contains tiktoken sentinels."""
    source_root = memorydata_root / "methods/a_mem/source/a_mem"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    import memory_layer  # type: ignore[import-not-found]

    encoder_class = memory_layer.OpenAIEmbeddingEncoder
    if getattr(encoder_class, "_repeatmem_literal_special_patch", False):
        return

    original_init = encoder_class.__init__

    def compatible_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self.encoding = _OrdinaryTextEncoding(self.encoding)

    encoder_class.__init__ = compatible_init
    encoder_class._repeatmem_literal_special_patch = True


def _mem0_allowed_action_ids(messages: Any) -> set[str]:
    if not isinstance(messages, list) or not messages:
        return set()
    prompt = str(messages[-1].get("content", ""))
    anchor = prompt.find("Below is the current content of my memory")
    fence = chr(96) * 3
    block_start = prompt.find(fence, anchor)
    block_end = prompt.find(fence, block_start + len(fence))
    if anchor < 0 or block_start < 0 or block_end < 0:
        return set()
    memory_block = prompt[block_start + len(fence):block_end]
    return set(
        re.findall(r"""["']id["']\s*:\s*["']([^"']+)["']""", memory_block)
    )


def _mem0_without_blank_facts(response_text: str) -> str:
    """Discard fact entries with no semantic content before embedding."""
    try:
        payload = json.loads(response_text)
    except (TypeError, json.JSONDecodeError):
        return response_text
    if not isinstance(payload, dict) or not isinstance(payload.get("facts"), list):
        return response_text
    facts = payload["facts"]
    if any(not isinstance(fact, str) for fact in facts):
        return response_text
    retained = [fact for fact in facts if fact.strip()]
    if len(retained) == len(facts):
        return response_text
    payload["facts"] = retained
    return json.dumps(payload, ensure_ascii=False)


def _mem0_action_semantic_errors(
    response_text: str, allowed_ids: set[str]
) -> list[str]:
    try:
        payload = json.loads(response_text)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    errors = []
    for index, action in enumerate(payload.get("memory") or []):
        if not isinstance(action, dict):
            continue
        event = str(action.get("event", "")).upper()
        memory_id = str(action.get("id", ""))
        text = str(action.get("text", ""))
        if event in {"UPDATE", "DELETE"} and memory_id not in allowed_ids:
            errors.append(
                f"action[{index}] {event} id={memory_id!r} is not an available ID"
            )
        if event != "NONE" and not text.strip():
            errors.append(f"action[{index}] {event} has empty text")
    return errors


def _mem0_invalid_action_ids(response_text: str, allowed_ids: set[str]) -> list[str]:
    try:
        payload = json.loads(response_text)
    except (TypeError, json.JSONDecodeError):
        return []
    invalid = []
    for action in payload.get("memory") or []:
        event = str(action.get("event", "")).upper()
        memory_id = str(action.get("id", ""))
        if event in {"UPDATE", "DELETE"} and memory_id not in allowed_ids:
            invalid.append(memory_id)
    return invalid


def _install_mem0_action_id_compatibility(memorydata_root: Path) -> None:
    """Retry schema-valid Mem0 actions that hallucinate an unavailable ID."""
    source_root = memorydata_root / "methods/mem0/source"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from mem0.llms.openai import OpenAILLM  # type: ignore[import-not-found]

    if getattr(OpenAILLM, "_repeatmem_action_id_patch", False):
        return
    original_generate = OpenAILLM.generate_response

    def compatible_generate(
        self: Any,
        messages: Any,
        response_format: Any = None,
        tools: Any = None,
        tool_choice: str = "auto",
    ) -> Any:
        response = original_generate(
            self,
            messages,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
        )
        schema_name = (
            (response_format or {}).get("json_schema", {}).get("name")
            if isinstance(response_format, dict)
            else None
        )
        if not isinstance(response, str):
            return response
        if schema_name == "mem0_fact_extraction":
            return _mem0_without_blank_facts(response)
        if schema_name != "mem0_memory_actions":
            return response

        allowed_ids = _mem0_allowed_action_ids(messages)
        semantic_errors = _mem0_action_semantic_errors(response, allowed_ids)
        for _ in range(4):
            if not semantic_errors:
                return response
            allowed_text = ", ".join(sorted(allowed_ids)) if allowed_ids else "(none)"
            corrected_messages = [dict(message) for message in messages]
            corrected_messages[-1]["content"] = (
                str(corrected_messages[-1].get("content", ""))
                + "\n\nCRITICAL ID CORRECTION:\n"
                + "For UPDATE or DELETE, id must be exactly one of these IDs: "
                + allowed_text
                + ". If none applies, use ADD or NONE. Do not use a session ID, "
                + "UUID, memory text, or any other number. ADD, UPDATE, and DELETE "
                + "must have non-empty text. Problems in the previous response: "
                + "; ".join(semantic_errors)
            )
            response = original_generate(
                self,
                corrected_messages,
                response_format=response_format,
                tools=tools,
                tool_choice=tool_choice,
            )
            semantic_errors = _mem0_action_semantic_errors(response, allowed_ids)

        raise ValueError(
            "Mem0 action validation still failed after retries: "
            + "; ".join(semantic_errors)
        )

    OpenAILLM.generate_response = compatible_generate
    OpenAILLM._repeatmem_action_id_patch = True


def _build_one_native_index(
    context_index: int, save_folder_text: str, force_rebuild: bool
) -> dict[str, Any]:
    """Build one isolated exp_N directory inside a worker process."""
    state = _NATIVE_WORKER_STATE
    if not state:
        raise RuntimeError("Native worker state was not initialized")

    save_folder = Path(save_folder_text)
    memorydata_root = Path(state["memorydata_root"])
    os.chdir(memorydata_root)
    install_native_completion_compatibility()
    if state["baseline"] == "a_mem" and state.get(
        "install_a_mem_embedding_compatibility", True
    ):
        _install_a_mem_embedding_compatibility(memorydata_root)
    if state["baseline"] == "mem0":
        # MemoryData reads MEM0_DIR as process-global state. Every task gets a
        # fresh process and a context-local configuration directory.
        os.environ["MEM0_DIR"] = str(save_folder / "mem0_home")
        _install_mem0_action_id_compatibility(memorydata_root)

    print(
        f"[worker {os.getpid()} start] {state['baseline']} context={context_index}",
        flush=True,
    )
    started = time.monotonic()
    agent, _ = state["initialize_and_memorize_agent"](
        state["agent_config"],
        state["dataset_config"],
        str(save_folder),
        state["context_chunks"][context_index],
        context_index,
        state["total_contexts"],
        force_rebuild=force_rebuild,
    )
    del agent
    inspection = inspect_native_index(state["baseline"], save_folder)
    if inspection["status"] != "ready":
        raise RuntimeError(
            f"Native adapter did not produce a complete index: {save_folder}"
        )
    return {
        "context_index": context_index,
        "pid": os.getpid(),
        "duration_seconds": time.monotonic() - started,
    }


def _native_process_entry(
    send_connection: Any,
    context_index: int,
    save_folder_text: str,
    force_rebuild: bool,
) -> None:
    """Send one worker result without letting an exception poison other tasks."""
    try:
        result = _build_one_native_index(
            context_index, save_folder_text, force_rebuild
        )
        payload = {"ok": True, "result": result}
    except BaseException as exc:
        payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    try:
        send_connection.send(payload)
    finally:
        send_connection.close()


def _run_isolated_native_tasks(
    task_arguments: list[tuple[int, str, bool]], max_workers: int
):
    """Run each context in a fresh process and isolate abrupt native exits."""
    process_context = multiprocessing.get_context("fork")
    pending = iter(task_arguments)
    active: dict[Any, tuple[Any, tuple[int, str, bool]]] = {}
    exhausted = False

    def fill_slots() -> None:
        nonlocal exhausted
        while not exhausted and len(active) < max_workers:
            try:
                arguments = next(pending)
            except StopIteration:
                exhausted = True
                break
            receive_connection, send_connection = process_context.Pipe(duplex=False)
            process = process_context.Process(
                target=_native_process_entry,
                args=(send_connection, *arguments),
            )
            process.start()
            send_connection.close()
            active[receive_connection] = (process, arguments)

    fill_slots()
    try:
        while active:
            ready_connections = wait_for_connections(list(active), timeout=0.5)
            for connection in ready_connections:
                process, arguments = active.pop(connection)
                try:
                    payload = connection.recv()
                except EOFError:
                    process.join()
                    payload = {
                        "ok": False,
                        "error_type": "WorkerExit",
                        "error": (
                            "Native worker exited before returning a result "
                            f"(pid={process.pid}, exitcode={process.exitcode})"
                        ),
                    }
                finally:
                    connection.close()
                process.join()
                if payload["ok"]:
                    yield arguments, payload["result"], None
                else:
                    yield arguments, None, payload
                fill_slots()
    finally:
        for connection, (process, _) in active.items():
            connection.close()
            if process.is_alive():
                process.terminate()
            process.join()


def build_native_indexes(args: argparse.Namespace) -> dict[str, Any]:
    """Use MemoryData construction code while deliberately skipping evaluation."""
    dataset_path = args.dataset.expanduser().resolve()
    memorydata_root = args.memorydata_root.expanduser().resolve()
    artifact_root = args.artifact_root.expanduser().resolve()
    result_path = args.result_json.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    question_ids = load_question_ids(dataset_path)
    validate_result_json(args.baseline, result_path, question_ids)
    result_payload = load_json(result_path)
    agent_config = dict(result_payload.get("agent_config") or {})
    dataset_config = dict(result_payload.get("dataset_config") or {})
    agent_name = str(agent_config.get("agent_name", "")).lower()
    if AGENT_NAME_PARTS[args.baseline] not in agent_name:
        raise ValueError(
            f"Result JSON agent {agent_name!r} does not match {args.baseline}"
        )

    dataset_config["test_files"] = str(dataset_path)
    dataset_config["max_test_samples"] = len(question_ids)
    agent_config["artifact_root"] = str(artifact_root)

    if not (memorydata_root / "utils/initialization.py").is_file():
        raise FileNotFoundError(f"MemoryData checkout is invalid: {memorydata_root}")
    sys.path.insert(0, str(memorydata_root))
    original_cwd = Path.cwd()
    try:
        os.chdir(memorydata_root)
        from utils.initialization import (  # type: ignore[import-not-found]
            create_agent_and_fetch_data,
            generate_agent_save_folder,
            initialize_and_memorize_agent,
        )

        _, context_chunks, _ = create_agent_and_fetch_data(agent_config, dataset_config)
        if len(context_chunks) != len(question_ids):
            raise ValueError(
                f"MemoryData loaded {len(context_chunks)} contexts for "
                f"{len(question_ids)} dataset questions"
            )
        plan = []
        for context_index in _selected_indices(args, len(context_chunks)):
            save_folder = Path(
                generate_agent_save_folder(agent_config, dataset_config, context_index)
            ).resolve()
            inspection = inspect_native_index(args.baseline, save_folder)
            if inspection["status"] == "ready" and not args.force:
                action = "skip_ready"
            elif inspection["status"] == "incomplete" and not (
                args.rebuild_incomplete or args.force
            ):
                action = "skip_incomplete"
            else:
                action = "build"
            plan.append((context_index, save_folder, inspection["status"], action))

        build_items = [item for item in plan if item[3] == "build"]
        if args.max_builds > 0:
            build_items = build_items[: args.max_builds]
        build_indices = {item[0] for item in build_items}
        report_items = []
        for context_index, save_folder, prior_status, action in plan:
            if action == "build" and context_index not in build_indices:
                action = "deferred_by_max_builds"
            report_items.append(
                {
                    "context_index": context_index,
                    "question_id": question_ids[context_index],
                    "index_dir": str(save_folder),
                    "prior_status": prior_status,
                    "action": action,
                }
            )

        if args.workers < 1:
            raise ValueError("--workers must be a positive integer")
        effective_workers = min(args.workers, len(build_items)) if build_items else 0
        print(
            f"{args.baseline}: selected={len(plan)} build={len(build_items)} "
            f"workers={effective_workers} dry_run={args.dry_run}"
        )
        if build_items and not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required to build native indexes")

        report = {
            "schema_version": 1,
            "created_at": utc_now(),
            "baseline": args.baseline,
            "dataset": str(dataset_path),
            "dataset_sha256": file_sha256(dataset_path),
            "memorydata_root": str(memorydata_root),
            "artifact_root": str(artifact_root),
            "result_config_source": str(result_path),
            "workers": effective_workers,
            "dry_run": args.dry_run,
            "items": report_items,
        }
        atomic_write_json(report_path, report)

        if not args.dry_run:
            total = len(context_chunks)
            _NATIVE_WORKER_STATE.clear()
            _NATIVE_WORKER_STATE.update(
                {
                    "baseline": args.baseline,
                    "memorydata_root": str(memorydata_root),
                    "agent_config": agent_config,
                    "dataset_config": dataset_config,
                    "context_chunks": context_chunks,
                    "total_contexts": total,
                    "initialize_and_memorize_agent": initialize_and_memorize_agent,
                }
            )
            item_by_context = {item["context_index"]: item for item in report_items}
            task_arguments = []
            for context_index, save_folder, prior_status, _ in build_items:
                force_rebuild = args.force or (
                    prior_status == "incomplete" and args.rebuild_incomplete
                )
                task_arguments.append((context_index, str(save_folder), force_rebuild))

            failures = []
            completed = 0
            results = _run_isolated_native_tasks(
                task_arguments, effective_workers
            )

            for arguments, result, error in results:
                context_index = arguments[0]
                report_item = item_by_context[context_index]
                completed += 1
                if error is None:
                    report_item.update(result)
                    report_item["action"] = "completed"
                    print(
                        f"[{completed}/{len(build_items)} complete] {args.baseline} "
                        f"context={context_index} pid={result['pid']} "
                        f"seconds={result['duration_seconds']:.1f}"
                    )
                else:
                    report_item["action"] = "failed"
                    report_item["error_type"] = error["error_type"]
                    report_item["error"] = error["error"]
                    if error.get("traceback"):
                        report_item["traceback"] = error["traceback"]
                    failures.append((context_index, error))
                    print(
                        f"[{completed}/{len(build_items)} failed] {args.baseline} "
                        f"context={context_index}: {error['error_type']}: "
                        f"{error['error']}",
                        file=sys.stderr,
                    )
                atomic_write_json(report_path, report)

            if failures:
                failed_contexts = ", ".join(str(index) for index, _ in failures)
                raise RuntimeError(
                    f"{len(failures)} native index builds failed: {failed_contexts}; "
                    f"see {report_path}"
                )
    finally:
        os.chdir(original_cwd)

    print(f"Build report: {report_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog = subparsers.add_parser(
        "catalog", help="Validate existing native indexes and write a portable manifest"
    )
    catalog.add_argument("--dataset", type=Path, required=True)
    catalog.add_argument(
        "--index-root", action="append", default=[], metavar="BASELINE=PATH"
    )
    catalog.add_argument(
        "--result-json", action="append", default=[], metavar="BASELINE=PATH"
    )
    catalog.add_argument("--output", type=Path, required=True)

    build = subparsers.add_parser(
        "build", help="Build missing native indexes without evaluation queries"
    )
    build.add_argument("--baseline", choices=BASELINES, required=True)
    build.add_argument("--dataset", type=Path, required=True)
    build.add_argument("--memorydata-root", type=Path, required=True)
    build.add_argument("--artifact-root", type=Path, required=True)
    build.add_argument("--result-json", type=Path, required=True)
    build.add_argument("--report", type=Path, required=True)
    build.add_argument("--start", type=int, default=0)
    build.add_argument("--end", type=int)
    build.add_argument("--indices", default="")
    build.add_argument("--max-builds", type=int, default=0)
    build.add_argument("--workers", type=int, default=4)
    build.add_argument("--dry-run", action="store_true")
    build.add_argument("--rebuild-incomplete", action="store_true")
    build.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "catalog":
            index_roots = parse_assignments(args.index_root, "--index-root")
            result_paths = parse_assignments(args.result_json, "--result-json")
            if not index_roots:
                raise ValueError("At least one --index-root is required")
            unknown_results = set(result_paths) - set(index_roots)
            if unknown_results:
                raise ValueError(
                    "--result-json has no matching --index-root for: "
                    + ", ".join(sorted(unknown_results))
                )
            output_path = args.output.expanduser().resolve()
            payload = create_catalog(
                dataset_path=args.dataset.expanduser().resolve(),
                index_roots=index_roots,
                result_paths=result_paths,
                output_path=output_path,
            )
            print_catalog_summary(payload, output_path)
        else:
            build_native_indexes(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
