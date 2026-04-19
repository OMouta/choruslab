"""Tests for turn order and orchestrator termination behavior."""

from __future__ import annotations

import unittest

from choruslab.core import OrchestratorConfig, SequentialTurnSelector, SimulationOrchestrator
from choruslab.core.state import SimulationState
from choruslab.providers import GenerateResponse, ProviderUnavailableError, StreamChunk

from tests.helpers import FailingProvider, StaticProvider, make_scenario


class _ChunkedProvider:
    """Provider double that emits multiple streamed chunks."""

    name = "ollama"

    def is_available(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return ["gemma4:e4b"]

    def generate(self, request):
        return GenerateResponse(text="unused", provider=self.name, model=request.model)

    def stream_generate(self, request):
        yield StreamChunk(text="part one", channel="response")
        yield StreamChunk(text="part two", channel="response")
        yield StreamChunk(text="part three", channel="response", done=True)


class TurnOrderAndOrchestratorTests(unittest.TestCase):
    """Cover turn sequencing and simulation stop conditions."""

    def test_sequential_turn_selector_rotates_and_advances_rounds(self) -> None:
        scenario = make_scenario()
        selector = SequentialTurnSelector(scenario.characters)
        state = SimulationState()

        self.assertEqual("Alpha", selector.get_active_character(state).name)
        selector.advance(state)
        self.assertEqual("Beta", selector.get_active_character(state).name)
        self.assertEqual(1, state.round_index)
        selector.advance(state)
        self.assertEqual("Alpha", selector.get_active_character(state).name)
        self.assertEqual(2, state.round_index)

    def test_orchestrator_stops_after_max_rounds(self) -> None:
        scenario = make_scenario(max_rounds=1)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": StaticProvider(["A turn", "B turn"])},
            config=OrchestratorConfig(stream=False),
        )

        result = orchestrator.run(scenario)

        self.assertEqual("max rounds reached", result.termination_reason)
        self.assertEqual(2, len(result.transcript.turns))
        self.assertEqual(["Alpha", "Beta"], [turn.speaker for turn in result.transcript.turns])

    def test_orchestrator_honors_dynamic_max_round_callback(self) -> None:
        scenario = make_scenario(max_rounds=1)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": StaticProvider(["A1", "B1", "A2", "B2"])},
            config=OrchestratorConfig(stream=False),
        )

        result = orchestrator.run(scenario, resolve_max_rounds=lambda: 2)

        self.assertEqual("max rounds reached", result.termination_reason)
        self.assertEqual(4, len(result.transcript.turns))
        self.assertEqual(["Alpha", "Beta", "Alpha", "Beta"], [turn.speaker for turn in result.transcript.turns])

    def test_orchestrator_can_resume_from_existing_state_after_max_rounds(self) -> None:
        scenario = make_scenario(max_rounds=1)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": StaticProvider(["A1", "B1", "A2", "B2"])},
            config=OrchestratorConfig(stream=False),
        )

        first_result = orchestrator.run(scenario, resolve_max_rounds=lambda: 1)
        first_result.state.clear_termination_reason()

        second_result = orchestrator.run(
            scenario,
            state=first_result.state,
            resolve_max_rounds=lambda: 2,
        )

        self.assertEqual("max rounds reached", second_result.termination_reason)
        self.assertEqual(4, len(second_result.transcript.turns))
        self.assertEqual(
            ["Alpha", "Beta", "Alpha", "Beta"],
            [turn.speaker for turn in second_result.transcript.turns],
        )

    def test_orchestrator_records_director_note_from_turn_context(self) -> None:
        scenario = make_scenario(max_rounds=1)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": StaticProvider(["Reply one.", "Reply two."])},
            config=OrchestratorConfig(stream=False),
        )

        result = orchestrator.run(
            scenario,
            resolve_turn_context=lambda _character, round_index, _max_rounds: {
                "director_note": f"Round {round_index} note"
            },
        )

        self.assertEqual("Round 1 note", result.transcript.turns[0].metadata["director_note"])
        self.assertEqual("Round 1 note", result.transcript.turns[1].metadata["director_note"])

    def test_orchestrator_terminates_after_provider_failure_threshold(self) -> None:
        scenario = make_scenario(max_rounds=3)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": FailingProvider(ProviderUnavailableError("timed out"))},
            config=OrchestratorConfig(provider_failure_threshold=2, stream=False),
        )

        result = orchestrator.run(scenario)

        self.assertEqual(
            "provider failure threshold exceeded for ollama",
            result.termination_reason,
        )
        self.assertEqual(0, len(result.transcript.turns))
        self.assertEqual("timed out", result.state.last_provider_error)

    def test_orchestrator_emits_turn_callbacks_in_non_stream_mode(self) -> None:
        scenario = make_scenario(max_rounds=1)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": StaticProvider(["First reply.", "Second reply."])},
            config=OrchestratorConfig(stream=False),
        )
        events: list[tuple[str, str, int | str]] = []

        result = orchestrator.run(
            scenario,
            on_turn_start=lambda character, round_index: events.append(
                ("start", character.name, round_index)
            ),
            on_turn_complete=lambda character, text: events.append(
                ("complete", character.name, text)
            ),
        )

        self.assertEqual("max rounds reached", result.termination_reason)
        self.assertEqual(
            [
                ("start", "Alpha", 1),
                ("complete", "Alpha", "First reply."),
                ("start", "Beta", 1),
                ("complete", "Beta", "Second reply."),
            ],
            events,
        )

    def test_orchestrator_stops_before_first_turn_when_requested(self) -> None:
        scenario = make_scenario(max_rounds=2)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": StaticProvider(["Should not run."])},
            config=OrchestratorConfig(stream=False),
        )

        result = orchestrator.run(scenario, should_stop=lambda: True)

        self.assertEqual("manual stop", result.termination_reason)
        self.assertEqual(0, len(result.transcript.turns))

    def test_orchestrator_stops_mid_stream_when_requested(self) -> None:
        scenario = make_scenario(max_rounds=1)
        orchestrator = SimulationOrchestrator(
            providers={"ollama": _ChunkedProvider()},
            config=OrchestratorConfig(stream=True),
        )
        stop_requested = False
        streamed_chunks: list[str] = []

        def on_stream_chunk(_character, chunk) -> None:
            nonlocal stop_requested
            streamed_chunks.append(chunk.text)
            stop_requested = True

        result = orchestrator.run(
            scenario,
            on_stream_chunk=on_stream_chunk,
            should_stop=lambda: stop_requested,
        )

        self.assertEqual("manual stop", result.termination_reason)
        self.assertEqual(["part one"], streamed_chunks)
        self.assertEqual(0, len(result.transcript.turns))
