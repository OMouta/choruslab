"""Stable per-run character color mapping."""

from __future__ import annotations

from collections.abc import Sequence

from choruslab.models.character import Character

DEFAULT_CHARACTER_STYLES = (
    "cyan",
    "magenta",
    "green",
    "yellow",
    "blue",
    "bright_red",
    "bright_cyan",
    "bright_green",
    "bright_magenta",
    "bright_blue",
)


def build_character_color_map(
    characters: Sequence[Character],
    *,
    enable_color: bool = True,
) -> dict[str, str]:
    """Assign a stable display style to each character for the current run."""
    if not enable_color:
        return {character.name: "" for character in characters}

    color_map: dict[str, str] = {}
    for index, character in enumerate(characters):
        color_map[character.name] = DEFAULT_CHARACTER_STYLES[
            index % len(DEFAULT_CHARACTER_STYLES)
        ]
    return color_map
