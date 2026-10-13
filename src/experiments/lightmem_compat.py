"""OpenAI request compatibility for native memory benchmark clients."""

from __future__ import annotations

import re
import sys
from functools import wraps
from pathlib import Path
from typing import Any


def normalize_completion_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """Normalize token budgets and GPT-6 reasoning sampling parameters."""
    model = str(parameters.get("model", "")).rsplit("/", 1)[-1].lower()
    if not re.match(r"(?:gpt-[56](?:[.-]|$)|o[134](?:-|$))", model):
        return parameters
    normalized = dict(parameters)
    if "max_tokens" in normalized:
        budget = normalized.pop("max_tokens")
        normalized.setdefault("max_completion_tokens", budget)
    # GPT-6 defaults to reasoning enabled. Sampling controls are supported
    # only when reasoning_effort is explicitly set to "none".
    if model.startswith("gpt-6") and normalized.get("reasoning_effort") != "none":
        for field in ("temperature", "top_p", "top_logprobs", "logprobs"):
            normalized.pop(field, None)
    return normalized


def install_client_completion_compatibility(client: Any) -> None:
    """Adapt a manager or native answer client's Chat Completions requests."""
    completions = client.chat.completions
    original_create = completions.create
    if getattr(original_create, "_repeatmem_completion_compatibility", False) is True:
        return

    @wraps(original_create)
    def compatible_create(*call_args: Any, **parameters: Any) -> Any:
        return original_create(
            *call_args, **normalize_completion_parameters(parameters)
        )

    compatible_create._repeatmem_completion_compatibility = True
    completions.create = compatible_create


def install_native_completion_compatibility() -> None:
    """Cover all native clients inside an isolated baseline worker process."""
    from openai.resources.chat.completions import Completions

    original_create = Completions.create
    if getattr(original_create, "_repeatmem_completion_compatibility", False) is True:
        return

    @wraps(original_create)
    def compatible_create(self: Any, *args: Any, **parameters: Any) -> Any:
        return original_create(self, *args, **normalize_completion_parameters(parameters))

    compatible_create._repeatmem_completion_compatibility = True
    Completions.create = compatible_create


def install_lightmem_openai_compatibility(memorydata_root: Path) -> None:
    """Adapt each native manager's client before any threaded extraction calls."""
    source = str((Path(memorydata_root) / "methods/lightmem/source").resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from lightmem.factory.memory_manager.openai import OpenaiManager

    if getattr(OpenaiManager, "_repeatmem_completion_compatibility", False):
        return
    original_init = OpenaiManager.__init__

    @wraps(original_init)
    def compatible_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        install_client_completion_compatibility(self.client)

    OpenaiManager.__init__ = compatible_init
    OpenaiManager._repeatmem_completion_compatibility = True
