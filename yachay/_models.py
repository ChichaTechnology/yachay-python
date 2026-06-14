"""
Typed result objects for the Yachay API.

All objects are immutable dataclasses parsed from the JSON returned by the API.
They mirror the OpenAI response shape so that code already written against the
OpenAI SDK can be migrated with minimal changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Message:
    """A single chat message (role + content)."""

    role: str
    content: str

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "Message":
        return cls(
            role=data["role"],
            content=data.get("content") or "",
        )


@dataclass(frozen=True)
class Choice:
    """One completion choice returned by the model."""

    index: int
    message: Message
    finish_reason: Optional[str]

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "Choice":
        return cls(
            index=data.get("index", 0),
            message=Message._from_dict(data["message"]),
            finish_reason=data.get("finish_reason"),
        )


@dataclass(frozen=True)
class Usage:
    """Token usage for a completion request."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "Usage":
        return cls(
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
            total_tokens=data.get("total_tokens", 0),
        )


@dataclass(frozen=True)
class ChatCompletion:
    """A completed chat response from the API.

    Attributes:
        id: Unique identifier for this completion.
        object: Always ``"chat.completion"``.
        created: Unix timestamp when the completion was created.
        model: The model that generated the response.
        choices: List of completion choices (usually one).
        usage: Token usage breakdown.
    """

    id: str
    object: str
    created: int
    model: str
    choices: List[Choice]
    usage: Usage

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "ChatCompletion":
        return cls(
            id=data.get("id", ""),
            object=data.get("object", "chat.completion"),
            created=data.get("created", 0),
            model=data.get("model", ""),
            choices=[Choice._from_dict(c) for c in data.get("choices", [])],
            usage=Usage._from_dict(data.get("usage") or {}),
        )


@dataclass(frozen=True)
class Model:
    """A model available for inference."""

    id: str
    display_name: str = ""

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "Model":
        # The playground models endpoint may return objects or plain strings.
        # Backend returns objects keyed by "slug" (+ display_name, parameters_b, etc.)
        if isinstance(data, str):
            return cls(id=data)
        model_id = data.get("id") or data.get("model_id") or data.get("slug", "")
        display_name = data.get("display_name", "")
        return cls(id=model_id, display_name=display_name)


@dataclass(frozen=True)
class ModelList:
    """List of available inference models."""

    data: List[Model]

    @classmethod
    def _from_dict(cls, payload: Any) -> "ModelList":
        # Accept {"data": [...]} or a bare list.
        if isinstance(payload, list):
            items = payload
        else:
            items = payload.get("data", payload.get("models", []))
        return cls(data=[Model._from_dict(m) for m in items])
