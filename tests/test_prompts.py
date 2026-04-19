"""Tests for deterministic prompt building."""

from __future__ import annotations

import unittest

from choruslab.core.prompts import build_character_prompt

from tests.helpers import make_scenario


class PromptBuilderTests(unittest.TestCase):
    """Validate prompt structure and transcript windowing."""

    def test_prompt_builder_is_deterministic_and_includes_required_sections(self) -> None:
        scenario = make_scenario()
        character = scenario.characters[0]
        transcript_turns = [
            {"speaker": "Beta", "model": "gemma4:e4b", "text": "First reply."},
            {"speaker": "Alpha", "model": "gemma4:e4b", "text": "Second reply."},
        ]

        prompt_one = build_character_prompt(scenario, character, transcript_turns)
        prompt_two = build_character_prompt(scenario, character, transcript_turns)

        self.assertEqual(prompt_one, prompt_two)
        for section in (
            "Scenario",
            "Rules",
            "Your identity",
            "Your goals",
            "Your speaking style",
            "Private knowledge",
            "Recent conversation",
            "Instructions",
        ):
            self.assertIn(section, prompt_one)
        self.assertIn("Now respond as Alpha.", prompt_one)

    def test_prompt_builder_applies_transcript_window(self) -> None:
        scenario = make_scenario()
        character = scenario.characters[0]
        transcript_turns = [
            {"speaker": "One", "text": "Oldest."},
            {"speaker": "Two", "text": "Middle."},
            {"speaker": "Three", "text": "Newest."},
        ]

        prompt = build_character_prompt(
            scenario,
            character,
            transcript_turns,
            transcript_window_size=2,
        )

        self.assertNotIn("Oldest.", prompt)
        self.assertIn("Middle.", prompt)
        self.assertIn("Newest.", prompt)

    def test_prompt_builder_rejects_negative_window_size(self) -> None:
        scenario = make_scenario()

        with self.assertRaises(ValueError):
            build_character_prompt(
                scenario,
                scenario.characters[0],
                transcript_window_size=-1,
            )

    def test_prompt_builder_includes_round_guidance_and_director_note(self) -> None:
        scenario = make_scenario(max_rounds=4)
        prompt = build_character_prompt(
            scenario,
            scenario.characters[0],
            current_round=3,
            max_rounds=4,
            director_note="Push toward a concrete final answer this round.",
        )

        self.assertIn("Round status", prompt)
        self.assertIn("Current round: 3 of 4", prompt)
        self.assertIn("Rounds remaining including this one: 2", prompt)
        self.assertIn("Director note", prompt)
        self.assertIn("Push toward a concrete final answer this round.", prompt)
