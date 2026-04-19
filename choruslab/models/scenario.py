"""Scenario domain models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from choruslab.models.character import Character
from choruslab.models.termination import TerminationConfig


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


class Scenario(BaseModel):
    """Top-level scenario configuration loaded from YAML."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    title: str
    description: str
    scene_setup: str = ""
    rules: list[str] = Field(default_factory=list)
    termination: TerminationConfig
    initial_world_state: dict[str, Any] = Field(default_factory=dict)
    characters: list[Character]

    @field_validator("title", "description", "scene_setup", mode="before")
    @classmethod
    def normalize_text_fields(cls, value: Any) -> str:
        return _normalize_text(value)

    @field_validator("rules", mode="before")
    @classmethod
    def normalize_rules(cls, value: Any) -> list[str]:
        return _normalize_text_list(value)
