"""Tests for live `run` command output."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from choruslab.cli.app import app
from choruslab.core.state import SimulationState
from choruslab.providers import StreamChunk

from tests.helpers import make_result, make_scenario


class _FakeOrchestrator:
    """Orchestrator stub that exercises live output callbacks."""

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs

    def run(
        self,
        scenario,
        state=None,
        run_metadata=None,
        *,
        on_turn_start=None,
        on_stream_chunk=None,
        on_turn_complete=None,
        on_stream_fallback=None,
    ):
        first = scenario.characters[0]
        second = scenario.characters[1]

        if on_turn_start is not None:
            on_turn_start(first, 1)
        if on_turn_complete is not None:
            on_turn_complete(first, "First reply.")

        if on_turn_start is not None:
            on_turn_start(second, 1)
        if on_turn_complete is not None:
            on_turn_complete(second, "Second reply.")

        return make_result(
            scenario=scenario,
            turns=[
                {"speaker": first.name, "model": first.model, "text": "First reply."},
                {"speaker": second.name, "model": second.model, "text": "Second reply."},
            ],
            run_metadata=dict(run_metadata or {}),
        )


class _FakeThinkingOrchestrator:
    """Orchestrator stub that emits visible reasoning chunks."""

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs

    def run(
        self,
        scenario,
        state=None,
        run_metadata=None,
        *,
        on_turn_start=None,
        on_stream_chunk=None,
        on_turn_complete=None,
        on_stream_fallback=None,
    ):
        first = scenario.characters[0]

        if on_turn_start is not None:
            on_turn_start(first, 1)
        if on_stream_chunk is not None:
            on_stream_chunk(first, StreamChunk(text="Reasoning trace.", channel="thinking"))
            on_stream_chunk(first, StreamChunk(text="Final answer.", channel="response"))
        if on_turn_complete is not None:
            on_turn_complete(first, "Final answer.")

        return make_result(
            scenario=scenario,
            turns=[
                {"speaker": first.name, "model": first.model, "text": "Final answer."},
            ],
            run_metadata=dict(run_metadata or {}),
        )


class RunOutputTests(unittest.TestCase):
    """Ensure non-stream runs print live turn output."""

    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_run_command_prints_turns_without_stream_flag(self) -> None:
        scenario = make_scenario(max_rounds=1)

        with patch("choruslab.cli.commands.run.load_scenario", return_value=scenario):
            with patch("choruslab.cli.commands.run.SimulationOrchestrator", _FakeOrchestrator):
                result = self.runner.invoke(app, ["run", "ignored.yaml", "--no-color"])

        self.assertEqual(0, result.exit_code)
        self.assertIn("Test Scenario", result.output)
        self.assertIn("[Round 1]", result.output)
        self.assertIn("Alpha (gemma4:e4b)", result.output)
        self.assertIn("First reply.", result.output)
        self.assertIn("Beta (gemma4:e4b)", result.output)
        self.assertIn("Second reply.", result.output)
        self.assertIn("Termination reason: max rounds reached", result.output)

    def test_run_command_prints_reasoning_when_enabled(self) -> None:
        scenario = make_scenario(max_rounds=1)

        with patch("choruslab.cli.commands.run.load_scenario", return_value=scenario):
            with patch(
                "choruslab.cli.commands.run.SimulationOrchestrator",
                _FakeThinkingOrchestrator,
            ):
                result = self.runner.invoke(
                    app,
                    ["run", "ignored.yaml", "--show-thinking", "--no-color"],
                )

        self.assertEqual(0, result.exit_code)
        self.assertIn("Reasoning:", result.output)
        self.assertIn("Reasoning trace.", result.output)
        self.assertIn("Answer:", result.output)
        self.assertIn("Final answer.", result.output)

    def test_resume_command_loads_transcript_without_restarting_run(self) -> None:
        scenario = make_scenario(max_rounds=1)
        state = SimulationState()
        state.append_turn(
            speaker="Alpha",
            provider="ollama",
            model="gemma4:e4b",
            text="Opening move.",
        )
        state.append_turn(
            speaker="Beta",
            provider="ollama",
            model="gemma4:e4b",
            text="Response.",
        )
        state.round_index = 2
        state.active_character_index = 0

        with patch(
            "choruslab.cli.commands.run.load_simulation_resume",
            return_value=(scenario, state, {"effective_max_rounds": 2}, "scenario.yaml"),
        ):
            result = self.runner.invoke(app, ["resume", "saved.json", "--no-color"])

        self.assertEqual(0, result.exit_code)
        self.assertIn("Test Scenario", result.output)
        self.assertIn("[Round 1]", result.output)
        self.assertIn("Alpha (gemma4:e4b)", result.output)
        self.assertIn("Opening move.", result.output)
        self.assertIn("Loaded transcript. Next round would start at round 2.", result.output)
