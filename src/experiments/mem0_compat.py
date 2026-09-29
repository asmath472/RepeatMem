"""Runtime compatibility fixes for malformed Mem0 structured responses."""

from __future__ import annotations

import ast
import json
import logging
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
_FACT_SCHEMA = "mem0_fact_extraction"
_ACTION_SCHEMA = "mem0_memory_actions"


def _response_schema_name(response_format: Any) -> str:
    if not isinstance(response_format, dict):
        return ""
    schema = response_format.get("json_schema")
    return str(schema.get("name") or "") if isinstance(schema, dict) else ""


def _message_text(messages: Any) -> str:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return ""
    return "\n".join(
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict)
    )


def _current_memories(messages: Any) -> dict[str, str]:
    """Extract temporary integer IDs from Mem0's action prompt."""
    prompt = _message_text(messages)
    marker = "Below is the current content of my memory"
    if marker not in prompt:
        return {}
    blocks = re.findall(r"```\s*([\s\S]*?)```", prompt.split(marker, 1)[1])
    if not blocks:
        return {}
    try:
        rows = ast.literal_eval(blocks[0].strip())
    except (SyntaxError, ValueError):
        return {}
    if not isinstance(rows, list):
        return {}
    return {
        str(row.get("id")): str(row.get("text") or "")
        for row in rows
        if isinstance(row, dict) and row.get("id") is not None
    }


def _load_json_response(response: Any) -> dict[str, Any] | None:
    if isinstance(response, dict):
        return dict(response)
    if not isinstance(response, str):
        return None
    content = response.strip()
    fenced = re.fullmatch(
        r"```(?:json)?\s*([\s\S]*?)\s*```", content, flags=re.IGNORECASE
    )
    if fenced:
        content = fenced.group(1)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def sanitize_mem0_response(
    response: Any, *, messages: Any, response_format: Any
) -> Any:
    """Normalize invalid Mem0 actions while leaving valid output unchanged."""
    schema_name = _response_schema_name(response_format)
    if schema_name not in {_FACT_SCHEMA, _ACTION_SCHEMA}:
        return response
    payload = _load_json_response(response)
    if payload is None:
        return response

    changed = False
    if schema_name == _FACT_SCHEMA:
        facts = payload.get("facts")
        if not isinstance(facts, list):
            return response
        normalized = [
            fact.strip() for fact in facts if isinstance(fact, str) and fact.strip()
        ]
        changed = normalized != facts
        payload["facts"] = normalized
    else:
        actions = payload.get("memory")
        if not isinstance(actions, list):
            return response
        current = _current_memories(messages)
        claimed_existing_ids: set[str] = set()
        normalized_actions: list[Any] = []
        for raw_action in actions:
            if not isinstance(raw_action, dict):
                normalized_actions.append(raw_action)
                continue
            action = dict(raw_action)
            event = str(action.get("event") or "").strip().upper()
            memory_ref = str(action.get("id") or "").strip()
            text = str(action.get("text") or "")
            if event in {"ADD", "UPDATE"} and not text.strip():
                event = "NONE"
            elif event == "UPDATE" and memory_ref not in current:
                event = "ADD" if text.strip() else "NONE"
            elif event == "DELETE" and memory_ref not in current:
                event = "NONE"
            elif event in {"UPDATE", "DELETE"}:
                if memory_ref in claimed_existing_ids:
                    event = "NONE"
                else:
                    claimed_existing_ids.add(memory_ref)
                    if event == "DELETE" and not text.strip():
                        text = current.get(memory_ref, "")
            action["event"] = event
            action["text"] = text
            if event != raw_action.get("event") or text != raw_action.get("text"):
                changed = True
            normalized_actions.append(action)
        payload["memory"] = normalized_actions

    if not changed:
        return response
    LOGGER.warning("Normalized invalid Mem0 %s response", schema_name)
    return json.dumps(payload, ensure_ascii=False)


def install_mem0_response_compatibility(memorydata_root: Path) -> None:
    """Patch Mem0 response handling and time its native search call."""
    source_root = (Path(memorydata_root) / "methods" / "mem0" / "source").resolve()
    source_value = str(source_root)
    if source_value not in sys.path:
        sys.path.insert(0, source_value)
    from mem0.memory.main import Memory

    if getattr(Memory, "_repeatmem_response_compatibility", False):
        return
    original_search = Memory.search

    def timed_search(self: Any, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return original_search(self, *args, **kwargs)
        finally:
            self._repeatmem_last_search_seconds = time.perf_counter() - started

    Memory.search = timed_search
    original_init = Memory.__init__

    def compatible_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        llm_class = type(self.llm)
        if getattr(llm_class, "_repeatmem_response_compatibility", False):
            return
        original_generate = llm_class.generate_response

        def compatible_generate(
            llm_self: Any, *call_args: Any, **call_kwargs: Any
        ) -> Any:
            response = original_generate(llm_self, *call_args, **call_kwargs)
            messages = call_kwargs.get("messages")
            if messages is None and call_args:
                messages = call_args[0]
            return sanitize_mem0_response(
                response,
                messages=messages,
                response_format=call_kwargs.get("response_format"),
            )

        llm_class.generate_response = compatible_generate
        llm_class._repeatmem_response_compatibility = True

    Memory.__init__ = compatible_init
    Memory._repeatmem_response_compatibility = True
