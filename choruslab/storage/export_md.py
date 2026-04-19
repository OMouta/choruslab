"""Markdown transcript export utilities."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from choruslab.core.orchestrator import SimulationResult
from choruslab.storage.export_json import TranscriptExportError


def export_simulation_to_markdown(
    result: SimulationResult,
    *,
    scenario_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Export a simulation result to a Markdown transcript file."""
    scenario_file = Path(scenario_path).resolve()
    destination = _resolve_output_path(
        scenario_title=result.scenario.title,
        output_path=output_path,
    )
    content = build_simulation_markdown(
        result,
        scenario_path=scenario_file,
    )

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise TranscriptExportError(
            f"Could not write transcript export to {destination}: {exc.strerror or exc}."
        ) from exc

    return destination


def build_simulation_markdown(
    result: SimulationResult,
    *,
    scenario_path: str | Path,
) -> str:
    """Build Markdown transcript content for a simulation run."""
    scenario_file = Path(scenario_path).resolve()
    export_timestamp = datetime.now(UTC).isoformat()
    roster = ", ".join(character.name for character in result.scenario.characters)

    lines = [
        f"# {result.scenario.title}",
        "",
        "## Metadata",
        f"- Exported: {export_timestamp}",
        f"- Scenario file: {scenario_file}",
        f"- Roster: {roster}",
        f"- Effective max rounds: {result.run_metadata.get('effective_max_rounds', result.scenario.termination.max_rounds)}",
        f"- Seed: {result.run_metadata.get('seed')}",
        f"- Termination reason: {result.termination_reason}",
        "",
        "## Model Mapping",
    ]

    for character in result.scenario.characters:
        lines.append(
            f"- {character.name}: {character.provider} / {character.model}"
        )

    if result.transcript.turns:
        lines.extend(["", "## Transcript"])
    else:
        lines.extend(["", "## Transcript", "", "_No transcript turns were recorded._"])
        return "\n".join(lines) + "\n"

    current_round: int | None = None
    for turn in result.transcript.turns:
        if turn.round_index != current_round:
            current_round = turn.round_index
            lines.extend(["", f"### Round {current_round}", ""])

        lines.append(f"**{turn.speaker}** (`{turn.model}`)")
        lines.append("")
        lines.append(turn.text)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _resolve_output_path(
    *,
    scenario_title: str,
    output_path: str | Path | None,
) -> Path:
    """Resolve the markdown transcript export path."""
    if output_path is not None:
        resolved = Path(output_path).expanduser().resolve()
        if resolved.exists() and resolved.is_dir():
            raise TranscriptExportError(
                f"Export path points to a directory, not a file: {resolved}."
            )
        return resolved

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = _slugify(scenario_title)
    return (Path.cwd() / "transcripts" / f"{slug}-{timestamp}.md").resolve()


def _slugify(value: str) -> str:
    """Convert a scenario title into a safe filename stem."""
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "transcript"
