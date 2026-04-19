"""Shared test helpers for ChorusLab unit tests."""

from __future__ import annotations

from typing import Any

from choruslab.core import SimulationResult, SimulationState
from choruslab.models.scenario import Scenario
from choruslab.providers import BaseProvider, GenerateRequest, GenerateResponse, StreamChunk


def make_scenario(
    *,
    title: str = "Test Scenario",
    description: str = "A deterministic test scenario.",
    max_rounds: int = 2,
    characters: list[dict[str, Any]] | None = None,
) -> Scenario:
    """Build a valid scenario model for tests."""
    payload = {
        "title": title,
        "description": description,
        "termination": {"max_rounds": max_rounds},
        "characters": characters
        or [
            {
                "name": "Alpha",
                "provider": "ollama",
                "model": "gemma4:e4b",
                "personality": "Calm and analytical.",
                "goals": ["Clarify the situation."],
                "style": "Concise.",
                "private_knowledge": "Knows the missing context.",
            },
            {
                "name": "Beta",
                "provider": "ollama",
                "model": "gemma4:e4b",
                "personality": "Direct and skeptical.",
                "goals": ["Challenge weak assumptions."],
                "style": "Blunt.",
                "private_knowledge": "Distrusts Alpha.",
            },
        ],
    }
    return Scenario.model_validate(payload)


def make_result(
    *,
    scenario: Scenario | None = None,
    turns: list[dict[str, Any]] | None = None,
    termination_reason: str = "max rounds reached",
    run_metadata: dict[str, object] | None = None,
) -> SimulationResult:
    """Build a simulation result with optional transcript turns."""
    active_scenario = scenario or make_scenario()
    state = SimulationState()

    for turn in turns or []:
        state.append_turn(
            speaker=turn["speaker"],
            provider=turn.get("provider", "ollama"),
            model=turn.get("model", "gemma4:e4b"),
            text=turn["text"],
            metadata=turn.get("metadata", {}),
        )

    state.set_termination_reason(termination_reason)
    return SimulationResult(
        scenario=active_scenario,
        state=state,
        run_metadata=run_metadata or {"effective_max_rounds": active_scenario.termination.max_rounds},
    )


class StaticProvider(BaseProvider):
    """Provider test double that returns predetermined responses."""

    name = "ollama"

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or ["Default response."])
        self._index = 0

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return ["gemma4:e4b"]

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        if self._index < len(self._responses):
            text = self._responses[self._index]
        else:
            text = self._responses[-1]
        self._index += 1
        return GenerateResponse(
            text=text,
            provider=self.name,
            model=request.model,
        )

    def stream_generate(self, request: GenerateRequest):
        yield StreamChunk(text=self.generate(request).text, done=True)


class FailingProvider(BaseProvider):
    """Provider test double that fails in a configurable way."""

    name = "ollama"

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def is_available(self) -> bool:
        return False

    def list_models(self) -> list[str]:
        raise self._exc

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        raise self._exc

    def stream_generate(self, request: GenerateRequest):
        raise self._exc
