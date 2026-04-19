"""Runtime simulation state models and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from choruslab.models.transcript import Transcript, TranscriptTurn


@dataclass(slots=True)
class SimulationState:
    """Mutable state tracked during a simulation run."""

    round_index: int = 1
    active_character_index: int = 0
    transcript: Transcript = field(default_factory=Transcript)
    provider_failure_counts: dict[str, int] = field(default_factory=dict)
    termination_reason: str | None = None
    last_provider_error: str | None = None

    @property
    def active_turn_index(self) -> int:
        """Return the zero-based index for the next turn to append."""
        return len(self.transcript.turns)

    def append_turn(
        self,
        *,
        speaker: str,
        provider: str,
        model: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> TranscriptTurn:
        """Create and append a transcript turn using current state metadata."""
        turn = TranscriptTurn(
            round_index=self.round_index,
            turn_index=self.active_turn_index,
            speaker=speaker,
            provider=provider,
            model=model,
            text=text,
            metadata=metadata or {},
        )
        self.transcript.append_turn(turn)
        return turn

    def record_provider_failure(self, provider_name: str) -> int:
        """Increment and return the failure count for a provider."""
        current_count = self.provider_failure_counts.get(provider_name, 0) + 1
        self.provider_failure_counts[provider_name] = current_count
        return self.provider_failure_counts[provider_name]

    def reset_provider_failures(self, provider_name: str) -> None:
        """Reset the failure count for a provider."""
        self.provider_failure_counts[provider_name] = 0
        self.last_provider_error = None

    def set_active_character(self, character_index: int) -> None:
        """Update the active character index."""
        self.active_character_index = character_index

    def set_termination_reason(self, reason: str) -> None:
        """Mark the simulation as terminated for a specific reason."""
        self.termination_reason = reason.strip()

    def clear_termination_reason(self) -> None:
        """Clear any recorded termination reason so a run may continue."""
        self.termination_reason = None

    def set_last_provider_error(self, error_message: str) -> None:
        """Store the latest provider error message for user-facing reporting."""
        self.last_provider_error = error_message.strip()

    @property
    def is_terminated(self) -> bool:
        """Return whether the simulation has terminated."""
        return bool(self.termination_reason)
