"""Normalize MemBench and BEAM into RepeatMem's shared corpus schema.

The normalized representation keeps one top-level record per independently
indexed corpus and stores one or more questions in qa_pairs. It deliberately
contains raw sessions, while RepeatMem construction later receives only the
construction-safe projection.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from methods.common import atomic_write_json


BEAM_ABILITIES = (
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
)


def _slug(value: Any) -> str:
    text = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value if value is not None else "").strip())
    return text.strip("-") or "unknown"


def _dedupe(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    result = []
    for value in values:
        item = str(value if value is not None else "").strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


_MEMBENCH_QUOTED_TIME = re.compile(
    r"^'(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?)'"
    r"(?:\s+[A-Za-z]+)?$"
)


def _normalize_membench_time(value: Any) -> str:
    """Convert MemBench timestamps to the ISO form required by LightMem."""

    raw = str(value or "").strip()
    if not raw:
        return ""
    match = _MEMBENCH_QUOTED_TIME.fullmatch(raw)
    candidate = match.group("timestamp") if match else raw
    try:
        return datetime.fromisoformat(candidate).isoformat()
    except ValueError as exc:
        raise ValueError(f"Unsupported MemBench timestamp: {raw!r}") from exc


def entry_questions(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Return question views carrying their shared corpus fields."""
    corpus_id = str(entry.get("question_id") or "").strip()
    if not corpus_id:
        raise ValueError("Dataset corpus is missing question_id")
    raw_pairs = entry.get("qa_pairs")
    if raw_pairs is None:
        row = dict(entry)
        row["corpus_id"] = corpus_id
        return [row]
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ValueError(f"qa_pairs must be a non-empty list: {corpus_id}")

    shared = {key: value for key, value in entry.items() if key != "qa_pairs"}
    questions = []
    seen = set()
    for index, raw in enumerate(raw_pairs):
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid qa_pairs item: {corpus_id}/{index}")
        row = dict(shared)
        row.update(raw)
        question_id = str(raw.get("question_id") or "").strip()
        if not question_id or question_id in seen:
            raise ValueError(f"Missing/duplicate question ID: {corpus_id}/{question_id}")
        if not str(raw.get("question") or "").strip():
            raise ValueError(f"Question text is missing: {question_id}")
        seen.add(question_id)
        row["question_id"] = question_id
        row["corpus_id"] = corpus_id
        questions.append(row)
    return questions


def flatten_questions(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    questions = [question for entry in entries for question in entry_questions(entry)]
    ids = [str(question["question_id"]) for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset contains duplicate QA question IDs")
    return questions


def format_question_query(question: dict[str, Any]) -> str:
    text = str(question.get("question") or "").strip()
    date = str(question.get("question_date") or "").strip()
    if date:
        return (
            f"Question date (use as the current/reference date): {date}\n"
            "Use this date when interpreting relative dates and times.\n\n"
            f"Question: {text}"
        )
    return f"Question: {text}"


def _storage_text(text: str, chunk_id: str, source_ids: Sequence[str]) -> str:
    ids = _dedupe(source_ids)
    return (
        f"[LOCOMO_META chunk_id={chunk_id} source_ids={','.join(ids)}]\n"
        f"{str(text).strip()}"
    ).strip()


def _render_session(session_id: str, date: str, turns: Sequence[dict[str, Any]]) -> str:
    lines = [f"Session {session_id} ({date})"]
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        content = str(turn.get("content") or "").strip()
        if content:
            lines.append(f"{str(turn.get('role') or 'unknown').title()}: {content}")
    return "\n".join(lines)


def memorydata_runtime(
    entries: Sequence[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], list[list[tuple[Any, ...]]]]:
    """Build MemoryData-native chunks and QA tuples for normalized multi-QA corpora."""
    all_chunks = []
    all_queries = []
    query_index = 0
    for entry in entries:
        corpus_id = str(entry["question_id"])
        sessions = entry.get("haystack_sessions") or []
        session_ids = entry.get("haystack_session_ids") or []
        dates = entry.get("haystack_dates") or []
        if not (len(sessions) == len(session_ids) == len(dates)):
            raise ValueError(f"Session field length mismatch: {corpus_id}")
        chunks = []
        for turns, session_id, date in zip(sessions, session_ids, dates):
            source_ids = [str(session_id)]
            text = _render_session(str(session_id), str(date), turns or [])
            chunk_id = f"{corpus_id}_{session_id}"
            chunks.append(
                {
                    "text": text,
                    "storage_text": _storage_text(text, chunk_id, source_ids),
                    "chunk_id": chunk_id,
                    "source_ids": source_ids,
                }
            )
        queries = []
        for question in entry_questions(entry):
            metadata = {
                "dataset": str(question.get("benchmark") or "longmemeval").lower(),
                "question_id": str(question["question_id"]),
                "qa_pair_id": str(question["question_id"]),
                "corpus_id": corpus_id,
                "question_type": question.get("question_type"),
                "question_date": question.get("question_date"),
                "target_source_ids": question.get("answer_session_ids") or [],
                "rubric": question.get("rubric") or [],
                "query_index": query_index,
            }
            queries.append(
                (
                    format_question_query(question),
                    question.get("answer", ""),
                    str(question["question_id"]),
                    metadata,
                )
            )
            query_index += 1
        all_chunks.append(chunks)
        all_queries.append(queries)
    return all_chunks, all_queries


def _turn_from_membench(raw: Any) -> tuple[list[dict[str, str]], str]:
    if isinstance(raw, str):
        return [{"role": "user", "content": raw.strip()}], ""
    if not isinstance(raw, dict):
        return [{"role": "user", "content": str(raw)}], ""
    raw_date = str(raw.get("time") or "").strip()
    date = _normalize_membench_time(raw_date)
    place = str(raw.get("place") or "").strip()
    metadata_values = (
        f"place: {place}" if place else "",
        f"time: {raw_date}" if raw_date else "",
    )
    metadata = "; ".join(value for value in metadata_values if value)
    suffix = f"\n[{metadata}]" if metadata else ""
    user = str(raw.get("user_message") or raw.get("user") or "").strip()
    assistant = str(
        raw.get("assistant_message") or raw.get("assistant") or raw.get("agent") or ""
    ).strip()
    message = str(raw.get("message") or "").strip()
    turns = []
    if user:
        turns.append({"role": "user", "content": user + suffix})
    if assistant:
        turns.append({"role": "assistant", "content": assistant})
    if not turns and message:
        turns.append({"role": "user", "content": message + suffix})
    return turns or [{"role": "user", "content": str(raw)}], date


def _flatten_membench_messages(value: Any) -> Iterator[Any]:
    if isinstance(value, list):
        for item in value:
            yield from _flatten_membench_messages(item)
    else:
        yield value


def _membench_question(qa: dict[str, Any]) -> str:
    choices = qa.get("choices") or {}
    lines = [str(qa.get("question") or "").strip(), "", "Choices:"]
    for label in ("A", "B", "C", "D"):
        lines.append(f"{label}. {str(choices.get(label) or '').strip()}")
    lines.extend(["", "Return only the single uppercase choice letter (A, B, C, or D)."])
    return "\n".join(lines)


def load_membench(
    path: str | Path,
    *,
    agent_view: str = "FirstAgent",
    slice_name: str | None = None,
    branches: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    path = Path(path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("MemBench input must be an object keyed by branch")
    allowed = set(branches or [])
    slice_value = slice_name or path.stem
    entries = []
    for branch, trajectories in payload.items():
        if allowed and branch not in allowed:
            continue
        if not isinstance(trajectories, list):
            raise ValueError(f"MemBench branch must be a list: {branch}")
        for position, trajectory in enumerate(trajectories):
            if not isinstance(trajectory, dict):
                raise ValueError(f"Invalid MemBench trajectory: {branch}/{position}")
            qa = trajectory.get("QA") or {}
            corpus_id = (
                f"membench-{_slug(agent_view)}-{_slug(slice_value)}-"
                f"{_slug(branch)}-{position:06d}-t{_slug(trajectory.get('tid'))}"
            )
            sessions = []
            session_ids = []
            dates = []
            for step, raw in enumerate(
                _flatten_membench_messages(trajectory.get("message_list") or [])
            ):
                turns, date = _turn_from_membench(raw)
                sessions.append(turns)
                session_ids.append(f"{corpus_id}-step{step:06d}")
                dates.append(date)
            targets = qa.get("target_step_id") or []
            target_steps = []
            for target in targets:
                value = target[0] if isinstance(target, (list, tuple)) and target else target
                try:
                    target_steps.append(int(value))
                except (TypeError, ValueError):
                    continue
            answer_ids = [
                session_ids[index]
                for index in target_steps
                if 0 <= index < len(session_ids)
            ]
            unmapped_target_steps = [
                index
                for index in target_steps
                if not 0 <= index < len(session_ids)
            ]
            qid = f"{corpus_id}-q{_slug(qa.get('qid'))}"
            entries.append(
                {
                    "question_id": corpus_id,
                    "benchmark": "membench",
                    "benchmark_metadata": {
                        "agent_view": agent_view,
                        "slice": slice_value,
                        "branch": branch,
                        "trajectory_tid": trajectory.get("tid"),
                        "source": str(path),
                    },
                    "haystack_sessions": sessions,
                    "haystack_session_ids": session_ids,
                    "haystack_dates": dates,
                    "qa_pairs": [
                        {
                            "question_id": qid,
                            "question": _membench_question(qa),
                            "answer": str(qa.get("ground_truth") or "").strip().upper(),
                            "answer_text": qa.get("answer"),
                            "question_date": _normalize_membench_time(qa.get("time")),
                            "question_type": branch,
                            "answer_session_ids": _dedupe(answer_ids),
                            "unmapped_target_step_ids": unmapped_target_steps,
                        }
                    ],
                }
            )
            if limit and len(entries) >= limit:
                return entries
    if not entries:
        raise ValueError("No MemBench trajectories matched the selection")
    return entries


def _flatten_beam_messages(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, list):
        for item in value:
            yield from _flatten_beam_messages(item)
        return
    if not isinstance(value, dict):
        return
    if value.get("role") is not None and value.get("content") is not None:
        yield value
        return
    for child in value.values():
        yield from _flatten_beam_messages(child)


def _beam_reference(row: dict[str, Any]) -> str:
    for key in ("answer", "ideal_answer", "ideal_response", "ideal_summary"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    rubric = row.get("rubric") or []
    if isinstance(rubric, str):
        return rubric
    return "\n".join(str(item) for item in rubric)


def _source_chat_values(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for child in value.values():
            yield from _source_chat_values(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _source_chat_values(child)
    elif value is not None:
        yield str(value)


def load_beam(
    root: str | Path,
    *,
    scale: str = "1M",
    conversation_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    root = Path(root).expanduser().resolve()
    chat_root = root / "chats" / scale if (root / "chats" / scale).is_dir() else root
    if not chat_root.is_dir():
        raise FileNotFoundError(f"BEAM chat directory not found: {chat_root}")
    selected = set(str(value) for value in conversation_ids or [])
    directories = sorted(
        (item for item in chat_root.iterdir() if item.is_dir() and item.name.isdigit()),
        key=lambda item: int(item.name),
    )
    entries = []
    for directory in directories:
        if selected and directory.name not in selected:
            continue
        chat_path = directory / "chat.json"
        probing_path = directory / "probing_questions" / "probing_questions.json"
        if not chat_path.is_file() or not probing_path.is_file():
            raise FileNotFoundError(f"Incomplete BEAM conversation: {directory}")
        messages = list(
            _flatten_beam_messages(json.loads(chat_path.read_text(encoding="utf-8")))
        )
        sessions = []
        session_ids = []
        dates = []
        message_to_session = {}
        cursor = 0
        while cursor < len(messages):
            pair = [messages[cursor]]
            if (
                str(messages[cursor].get("role") or "").lower() == "user"
                and cursor + 1 < len(messages)
                and str(messages[cursor + 1].get("role") or "").lower() == "assistant"
            ):
                pair.append(messages[cursor + 1])
                cursor += 1
            session_id = (
                f"beam-{_slug(scale)}-{_slug(directory.name)}-chunk{len(sessions):06d}"
            )
            turns = []
            for message in pair:
                message_id = str(message.get("id", f"m{cursor}"))
                message_to_session[message_id] = session_id
                turns.append(
                    {
                        "role": str(message.get("role") or "unknown"),
                        "content": str(message.get("content") or "").strip(),
                    }
                )
            session_date = next(
                (
                    str(message.get("time_anchor"))
                    for message in pair
                    if str(message.get("time_anchor") or "").strip()
                ),
                "",
            )
            sessions.append(turns)
            session_ids.append(session_id)
            dates.append(session_date)
            cursor += 1

        probing = json.loads(probing_path.read_text(encoding="utf-8"))
        if not isinstance(probing, dict):
            raise ValueError(f"Invalid BEAM probing questions: {probing_path}")
        unknown = set(probing) - set(BEAM_ABILITIES)
        if unknown:
            raise ValueError(f"Unknown BEAM abilities: {sorted(unknown)}")
        qa_pairs = []
        corpus_id = f"beam-{_slug(scale)}-{_slug(directory.name)}"
        for ability in BEAM_ABILITIES:
            rows = probing.get(ability) or []
            if not isinstance(rows, list):
                raise ValueError(f"BEAM ability must be a list: {ability}")
            for index, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise ValueError(f"Invalid BEAM question: {ability}/{index}")
                rubric = row.get("rubric") or []
                if isinstance(rubric, str):
                    rubric = [rubric]
                raw_source_ids = _dedupe(
                    _source_chat_values(row.get("source_chat_ids"))
                )
                unknown_source_ids = [
                    value
                    for value in raw_source_ids
                    if value not in message_to_session
                ]
                if unknown_source_ids:
                    raise ValueError(
                        f"Unknown BEAM source_chat_ids: "
                        f"{directory.name}/{ability}/{unknown_source_ids[:10]}"
                    )
                source_ids = _dedupe(
                    message_to_session[value] for value in raw_source_ids
                )
                qa_pairs.append(
                    {
                        "question_id": f"{corpus_id}-{ability}-{index:03d}",
                        "question": str(row.get("question") or "").strip(),
                        "answer": _beam_reference(row),
                        "question_date": "",
                        "question_type": ability,
                        "answer_session_ids": source_ids,
                        "rubric": [str(item) for item in rubric],
                        "beam_question": row,
                    }
                )
        entries.append(
            {
                "question_id": corpus_id,
                "benchmark": "beam",
                "benchmark_metadata": {
                    "scale": scale,
                    "conversation_id": directory.name,
                    "source": str(directory),
                },
                "haystack_sessions": sessions,
                "haystack_session_ids": session_ids,
                "haystack_dates": dates,
                "qa_pairs": qa_pairs,
            }
        )
        if limit and len(entries) >= limit:
            break
    if not entries:
        raise ValueError("No BEAM conversations matched the selection")
    return entries


def write_normalized(
    entries: Sequence[dict[str, Any]], output: str | Path
) -> dict[str, Any]:
    output = Path(output).expanduser().resolve()
    atomic_write_json(output, list(entries))
    questions = flatten_questions(entries)
    return {
        "output": str(output),
        "corpus_count": len(entries),
        "question_count": len(questions),
        "session_count": sum(
            len(entry.get("haystack_sessions") or []) for entry in entries
        ),
    }
