"""JSON transcript export utilities."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from choruslab.core.orchestrator import SimulationResult


class TranscriptExportError(ValueError):
    """Raised when a transcript cannot be exported."""


def export_simulation_to_json(
    result: SimulationResult,
    *,
    scenario_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Export a simulation result to a JSON transcript file."""
    scenario_file = Path(scenario_path).resolve()
    destination = _resolve_output_path(
        scenario_title=result.scenario.title,
        output_path=output_path,
    )
    payload = build_simulation_json_payload(
        result,
        scenario_path=scenario_file,
    )

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        raise TranscriptExportError(
            f"Could not write transcript export to {destination}: {exc.strerror or exc}."
        ) from exc

    return destination


def build_simulation_json_payload(
    result: SimulationResult,
    *,
    scenario_path: str | Path,
) -> dict[str, object]:
    """Build the JSON-serializable transcript payload for a simulation run."""
    scenario_file = Path(scenario_path)
    export_timestamp = datetime.now(UTC).isoformat()
    roster = [character.name for character in result.scenario.characters]
    model_mapping = {
        character.name: {
            "provider": character.provider,
            "model": character.model,
        }
        for character in result.scenario.characters
    }

    return {
        "scenario_title": result.scenario.title,
        "timestamp": export_timestamp,
        "run_metadata": result.run_metadata,
        "roster": roster,
        "model_mapping": model_mapping,
        "config_reference": str(scenario_file),
        "turns": [
            {
                "round_index": turn.round_index,
                "turn_index": turn.turn_index,
                "speaker": turn.speaker,
                "provider": turn.provider,
                "model": turn.model,
                "text": turn.text,
                "timestamp": turn.timestamp.isoformat(),
                "metadata": turn.metadata,
            }
            for turn in result.transcript.turns
        ],
        "termination_reason": result.termination_reason,
    }


def _resolve_output_path(
    *,
    scenario_title: str,
    output_path: str | Path | None,
) -> Path:
    """Resolve the transcript export path."""
    if output_path is not None:
        resolved = Path(output_path).expanduser().resolve()
        if resolved.exists() and resolved.is_dir():
            raise TranscriptExportError(
                f"Export path points to a directory, not a file: {resolved}."
            )
        return resolved

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = _slugify(scenario_title)
    return (Path.cwd() / "transcripts" / f"{slug}-{timestamp}.json").resolve()


def _slugify(value: str) -> str:
    """Convert a scenario title into a safe filename stem."""
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "transcript"
