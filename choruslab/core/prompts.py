"""Deterministic prompt builder for character turns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from choruslab.models.character import Character
from choruslab.models.scenario import Scenario


TranscriptTurn = Mapping[str, Any] | object


def build_character_prompt(
    scenario: Scenario,
    character: Character,
    transcript_turns: Sequence[TranscriptTurn] | None = None,
    transcript_window_size: int = 8,
    *,
    current_round: int | None = None,
    max_rounds: int | None = None,
    director_note: str = "",
) -> str:
    """Build a deterministic turn prompt for a scenario character."""
    if transcript_window_size < 0:
        raise ValueError("`transcript_window_size` must be 0 or greater.")

    turns = list(transcript_turns or [])
    recent_turns = turns[-transcript_window_size:] if transcript_window_size else []

    sections = [
        f"You are {character.name}.",
        "",
        "Scenario",
        _format_scenario_block(scenario),
        "",
        "Rules",
        _format_bullet_list(scenario.rules, empty_message="- No additional scenario rules."),
        "",
        "Your identity",
        character.personality or "No personality details provided.",
        "",
        "Your goals",
        _format_bullet_list(character.goals, empty_message="- No explicit goals provided."),
        "",
        "Your speaking style",
        character.style or "No speaking style provided.",
        "",
        "Private knowledge",
        character.private_knowledge or "No private knowledge provided.",
        "",
        "Round status",
        _format_round_status(current_round=current_round, max_rounds=max_rounds),
        "",
        "Director note",
        director_note or "No additional director note for this round.",
        "",
        "Recent conversation",
        _format_recent_conversation(recent_turns),
        "",
        "Instructions",
        "- Stay in character.",
        "- Do not narrate for other characters.",
        "- Keep your response concise.",
        "- React to the latest dialogue.",
        "- Pursue your goals naturally.",
        "",
        f"Now respond as {character.name}.",
    ]
    return "\n".join(sections)


def _format_scenario_block(scenario: Scenario) -> str:
    """Format the scenario section for a prompt."""
    lines = [
        f"Title: {scenario.title}",
        f"Description: {scenario.description}",
    ]
    if scenario.scene_setup:
        lines.append(f"Scene setup: {scenario.scene_setup}")
    return "\n".join(lines)


def _format_bullet_list(items: Sequence[str], empty_message: str) -> str:
    """Format a deterministic bullet list block."""
    if not items:
        return empty_message
    return "\n".join(f"- {item}" for item in items)


def _format_recent_conversation(turns: Sequence[TranscriptTurn]) -> str:
    """Format the transcript window for prompt inclusion."""
    if not turns:
        return "No prior conversation yet."

    formatted_turns: list[str] = []
    for turn in turns:
        speaker = _get_turn_field(turn, "speaker", "name", "character_name") or "Unknown"
        text = _get_turn_field(turn, "text", "content", "message") or ""
        model = _get_turn_field(turn, "model")

        speaker_label = speaker
        if model:
            speaker_label = f"{speaker} ({model})"

        formatted_turns.append(f"- {speaker_label}: {text}")

    return "\n".join(formatted_turns)


def _format_round_status(*, current_round: int | None, max_rounds: int | None) -> str:
    """Format current-round guidance for prompt inclusion."""
    if not isinstance(current_round, int) or current_round < 1:
        return "Current round information unavailable."

    if not isinstance(max_rounds, int) or max_rounds < current_round:
        return f"Current round: {current_round}"

    rounds_remaining = max_rounds - current_round + 1
    return "\n".join(
        [
            f"Current round: {current_round} of {max_rounds}",
            f"Rounds remaining including this one: {rounds_remaining}",
        ]
    )


def _get_turn_field(turn: TranscriptTurn, *field_names: str) -> str:
    """Read a transcript turn field from either a mapping or an object."""
    for field_name in field_names:
        if isinstance(turn, Mapping) and field_name in turn:
            value = turn[field_name]
        else:
            value = getattr(turn, field_name, None)

        if value is None:
            continue

        normalized = str(value).strip()
        if normalized:
            return normalized

    return ""
