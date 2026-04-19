"""Termination configuration models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _normalize_text_list(value: Any) -> list[str]:
    """Normalize scalar-or-list inputs into a clean list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    else:
        items = list(value)
    return [str(item).strip() for item in items if str(item).strip()]


class TerminationConfig(BaseModel):
    """Scenario termination settings."""

    model_config = ConfigDict(extra="ignore")

    max_rounds: int
    stop_conditions: list[str] = Field(default_factory=list)

    @field_validator("stop_conditions", mode="before")
    @classmethod
    def normalize_stop_conditions(cls, value: Any) -> list[str]:
        return _normalize_text_list(value)
