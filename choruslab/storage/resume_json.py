"""JSON transcript resume loading utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from choruslab.core.state import SimulationState
from choruslab.models.scenario import Scenario
from choruslab.models.transcript import TranscriptTurn
from choruslab.utils.files import ScenarioLoadError, load_scenario


class TranscriptResumeError(ValueError):
    """Raised when a saved transcript cannot be resumed."""


def load_simulation_resume(
    transcript_path: str | Path,
) -> tuple[Scenario, SimulationState, dict[str, object], Path]:
    """Load a saved JSON transcript and rebuild simulation state for continuation."""
    file_path = Path(transcript_path).expanduser().resolve()
    payload = _load_json_payload(file_path)

    config_reference = payload.get("config_reference")
    if not isinstance(config_reference, str) or not config_reference.strip():
        raise TranscriptResumeError(
            "Saved transcript is missing `config_reference`, so the original scenario "
            "cannot be reloaded."
        )

    scenario_path = Path(config_reference).expanduser().resolve()
    try:
        scenario = load_scenario(scenario_path)
    except ScenarioLoadError as exc:
        raise TranscriptResumeError(
            f"Could not reload scenario referenced by transcript: {scenario_path}. {exc}"
        ) from exc

    state = SimulationState()
    turns = payload.get("turns")
    if not isinstance(turns, list):
        raise TranscriptResumeError(
            "Saved transcript JSON is missing a valid `turns` array."
        )

    for raw_turn in turns:
        try:
            turn = TranscriptTurn.model_validate(raw_turn)
        except Exception as exc:
            raise TranscriptResumeError(
                "Saved transcript contains an invalid turn entry."
            ) from exc
        state.transcript.append_turn(turn)

    _restore_turn_progression(state, scenario)

    run_metadata = payload.get("run_metadata")
    if not isinstance(run_metadata, dict):
        run_metadata = {}
    else:
        run_metadata = dict(run_metadata)

    previous_termination = payload.get("termination_reason")
    if isinstance(previous_termination, str) and previous_termination.strip():
        run_metadata["resumed_from_termination_reason"] = previous_termination.strip()
    run_metadata["resume_source"] = str(file_path)

    effective_max_rounds = _default_resume_max_rounds(
        state=state,
        scenario=scenario,
        run_metadata=run_metadata,
    )
    run_metadata["effective_max_rounds"] = effective_max_rounds

    return scenario, state, run_metadata, scenario_path


def _load_json_payload(file_path: Path) -> dict[str, Any]:
    """Load a JSON transcript payload from disk."""
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise TranscriptResumeError(
            f"Saved transcript file not found: {file_path}."
        ) from exc
    except OSError as exc:
        raise TranscriptResumeError(
            f"Unable to read saved transcript file: {file_path}. {exc.strerror or exc}"
        ) from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise TranscriptResumeError(
            f"Saved transcript is not valid JSON: {file_path}."
        ) from exc

    if not isinstance(payload, dict):
        raise TranscriptResumeError(
            f"Saved transcript must contain a top-level JSON object: {file_path}."
        )

    return payload


def _restore_turn_progression(state: SimulationState, scenario: Scenario) -> None:
    """Rebuild round and active-character progression from the saved transcript."""
    character_order = [character.name for character in scenario.characters]
    if not character_order:
        return

    active_index = 0
    round_index = 1

    for turn in state.transcript.turns:
        expected_speaker = character_order[active_index]
        if turn.speaker != expected_speaker:
            raise TranscriptResumeError(
                "Saved transcript does not match the scenario turn order. "
                f"Expected `{expected_speaker}` but found `{turn.speaker}`."
            )

        active_index = (active_index + 1) % len(character_order)
        if active_index == 0:
            round_index += 1

    state.round_index = round_index
    state.active_character_index = active_index
    state.clear_termination_reason()
    state.last_provider_error = None


def _default_resume_max_rounds(
    *,
    state: SimulationState,
    scenario: Scenario,
    run_metadata: dict[str, object],
) -> int:
    """Pick a max-round default that allows the resumed run to continue."""
    saved_value = run_metadata.get("effective_max_rounds")
    if not isinstance(saved_value, int) or saved_value < 1:
        saved_value = scenario.termination.max_rounds

    return max(saved_value, state.round_index)
