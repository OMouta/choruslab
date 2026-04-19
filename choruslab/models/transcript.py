"""Transcript models for runtime simulation records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TranscriptTurn(BaseModel):
    """A single recorded turn in a simulation transcript."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    round_index: int
    turn_index: int
    speaker: str
    provider: str
    model: str
    text: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("speaker", "provider", "model", "text", mode="before")
    @classmethod
    def normalize_text_fields(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()


class Transcript(BaseModel):
    """Container for transcript turns and simple append helpers."""

    model_config = ConfigDict(extra="ignore")

    turns: list[TranscriptTurn] = Field(default_factory=list)

    def append_turn(self, turn: TranscriptTurn) -> None:
        """Append a turn to the transcript in-place."""
        self.turns.append(turn)

    @property
    def last_turn(self) -> TranscriptTurn | None:
        """Return the last transcript turn, if one exists."""
        if not self.turns:
            return None
        return self.turns[-1]
