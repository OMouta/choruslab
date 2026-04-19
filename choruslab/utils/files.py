"""File and YAML loading utilities."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from choruslab.models.scenario import Scenario


class ScenarioLoadError(ValueError):
    """Raised when a scenario file cannot be loaded into typed models."""


def load_yaml_file(path: str | Path) -> object:
    """Load raw YAML data from disk."""
    file_path = Path(path)

    try:
        return yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ScenarioLoadError(
            f"Scenario file not found: {file_path}. Check the path and try again."
        ) from exc
    except OSError as exc:
        raise ScenarioLoadError(
            f"Unable to read scenario file: {file_path}. {exc.strerror or exc}"
        ) from exc
    except yaml.YAMLError as exc:
        raise ScenarioLoadError(
            "Invalid YAML in scenario file. "
            f"Check indentation, colons, and list formatting in {file_path}."
        ) from exc


def load_scenario(path: str | Path) -> Scenario:
    """Load a scenario YAML file into a typed Scenario model."""
    file_path = Path(path)
    raw_data = load_yaml_file(file_path)

    if not isinstance(raw_data, dict):
        raise ScenarioLoadError(
            f"Scenario file must contain a top-level mapping/object: {file_path}."
        )

    try:
        return Scenario.model_validate(raw_data)
    except ValidationError as exc:
        error_lines = [
            f"- {'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
        message = "\n".join(error_lines)
        raise ScenarioLoadError(
            "Scenario data is invalid. Fix the following fields and try again:\n"
            f"{message}"
        ) from exc
