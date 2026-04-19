"""Character domain models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _normalize_text(value: Any) -> str:
    """Normalize user-provided text fields into stripped strings."""
    if value is None:
        return ""
    return str(value).strip()


def _normalize_text_list(value: Any) -> list[str]:
    """Normalize scalar-or-list inputs into a clean list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    else:
        items = list(value)
    return [str(item).strip() for item in items if str(item).strip()]


class Character(BaseModel):
    """Configuration for a single scenario participant."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    name: str
    provider: str
    model: str
    personality: str
    goals: list[str] = Field(default_factory=list)
    style: str = ""
    private_knowledge: str = ""
    visibility_rules: list[str] = Field(default_factory=list)
    temperature: float | None = None
    model_params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "provider", "model", "personality", "style", "private_knowledge", mode="before")
    @classmethod
    def normalize_text_fields(cls, value: Any) -> str:
        return _normalize_text(value)

    @field_validator("goals", "visibility_rules", mode="before")
    @classmethod
    def normalize_list_fields(cls, value: Any) -> list[str]:
        return _normalize_text_list(value)
