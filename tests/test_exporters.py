"""Tests for JSON and Markdown transcript exporters."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from choruslab.storage import (
    TranscriptExportError,
    build_simulation_json_payload,
    build_simulation_markdown,
    export_simulation_to_json,
    load_simulation_resume,
)
from choruslab.cli.commands.run import _export_transcript

from tests.helpers import make_result, make_scenario


class ExporterTests(unittest.TestCase):
    """Cover transcript payload and export failure behavior."""

    def test_build_simulation_json_payload_contains_required_metadata(self) -> None:
        result = make_result(
            turns=[
                {
                    "speaker": "Alpha",
                    "text": "We should act now.",
                    "metadata": {"finish_reason": "stop"},
                }
            ],
            run_metadata={"effective_max_rounds": 2, "seed": 7},
        )

        payload = build_simulation_json_payload(result, scenario_path="scenario.yaml")

        self.assertEqual("Test Scenario", payload["scenario_title"])
        self.assertEqual(["Alpha", "Beta"], payload["roster"])
        self.assertEqual("max rounds reached", payload["termination_reason"])
        self.assertEqual(1, len(payload["turns"]))
        self.assertEqual("Alpha", payload["turns"][0]["speaker"])

    def test_build_simulation_markdown_is_round_structured(self) -> None:
        result = make_result(
            turns=[
                {"speaker": "Alpha", "text": "Opening argument."},
                {"speaker": "Beta", "text": "Counterpoint."},
            ]
        )

        markdown = build_simulation_markdown(result, scenario_path="scenario.yaml")

        self.assertIn("# Test Scenario", markdown)
        self.assertIn("## Metadata", markdown)
        self.assertIn("## Transcript", markdown)
        self.assertIn("### Round 1", markdown)
        self.assertIn("**Alpha** (`gemma4:e4b`)", markdown)
        self.assertIn("Counterpoint.", markdown)

    def test_export_simulation_to_json_rejects_directory_output_path(self) -> None:
        result = make_result()

        with TemporaryDirectory() as temp_dir:
            directory_path = Path(temp_dir)

            with self.assertRaises(TranscriptExportError) as context:
                export_simulation_to_json(
                    result,
                    scenario_path="scenario.yaml",
                    output_path=directory_path,
                )

        self.assertIn("directory", str(context.exception))

    def test_load_simulation_resume_rebuilds_state_from_saved_json(self) -> None:
        scenario = make_scenario(max_rounds=1)
        result = make_result(
            scenario=scenario,
            turns=[
                {"speaker": "Alpha", "text": "Opening move."},
                {"speaker": "Beta", "text": "Response."},
            ],
            run_metadata={"effective_max_rounds": 1, "seed": 3},
        )

        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            scenario_path = temp_path / "scenario.yaml"
            scenario_path.write_text(
                "\n".join(
                    [
                        "title: Test Scenario",
                        "description: A deterministic test scenario.",
                        "termination:",
                        "  max_rounds: 1",
                        "characters:",
                        "  - name: Alpha",
                        "    provider: ollama",
                        "    model: gemma4:e4b",
                        "    personality: Calm and analytical.",
                        "    goals:",
                        "      - Clarify the situation.",
                        "    style: Concise.",
                        "    private_knowledge: Knows the missing context.",
                        "  - name: Beta",
                        "    provider: ollama",
                        "    model: gemma4:e4b",
                        "    personality: Direct and skeptical.",
                        "    goals:",
                        "      - Challenge weak assumptions.",
                        "    style: Blunt.",
                        "    private_knowledge: Distrusts Alpha.",
                    ]
                ),
                encoding="utf-8",
            )
            transcript_path = export_simulation_to_json(
                result,
                scenario_path=scenario_path,
                output_path=temp_path / "saved.json",
            )

            loaded_scenario, state, run_metadata, loaded_scenario_path = load_simulation_resume(
                transcript_path
            )

        self.assertEqual("Test Scenario", loaded_scenario.title)
        self.assertEqual(scenario_path.resolve(), loaded_scenario_path)
        self.assertEqual(2, len(state.transcript.turns))
        self.assertEqual(2, state.round_index)
        self.assertEqual(0, state.active_character_index)
        self.assertIsNone(state.termination_reason)
        self.assertEqual(2, run_metadata["effective_max_rounds"])
        self.assertEqual("max rounds reached", run_metadata["resumed_from_termination_reason"])

    def test_export_transcript_can_force_markdown_without_output_path(self) -> None:
        result = make_result(
            turns=[{"speaker": "Alpha", "text": "Opening argument."}],
        )

        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            scenario_path = temp_path / "scenario.yaml"
            scenario_path.write_text("title: Placeholder\n", encoding="utf-8")

            original_cwd = Path.cwd()
            try:
                import os

                os.chdir(temp_path)
                export_path, export_label = _export_transcript(
                    result,
                    scenario_file=str(scenario_path),
                    output=None,
                    export_format="markdown",
                )
            finally:
                os.chdir(original_cwd)

        self.assertEqual("Markdown", export_label)
        self.assertEqual(".md", export_path.suffix)
