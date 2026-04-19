"""Tests for scenario loading and validation."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from choruslab.providers import ProviderUnavailableError
from choruslab.schemas.validators import (
    validate_scenario,
    validate_scenario_compatibility,
)
from choruslab.utils.files import ScenarioLoadError, load_scenario

from tests.helpers import FailingProvider, StaticProvider, make_scenario


class LoaderAndValidationTests(unittest.TestCase):
    """Cover scenario file loading and validation rules."""

    def test_load_scenario_missing_file_raises_actionable_error(self) -> None:
        missing_path = Path("does-not-exist.yaml")

        with self.assertRaises(ScenarioLoadError) as context:
            load_scenario(missing_path)

        self.assertIn("Scenario file not found", str(context.exception))

    def test_load_scenario_malformed_yaml_raises_actionable_error(self) -> None:
        with TemporaryDirectory() as temp_dir:
            scenario_path = Path(temp_dir) / "broken.yaml"
            scenario_path.write_text("title: [oops\n", encoding="utf-8")

            with self.assertRaises(ScenarioLoadError) as context:
                load_scenario(scenario_path)

        self.assertIn("Invalid YAML", str(context.exception))

    def test_validate_scenario_reports_duplicate_names(self) -> None:
        scenario = make_scenario(
            characters=[
                {
                    "name": "Alpha",
                    "provider": "ollama",
                    "model": "gemma4:e4b",
                    "personality": "Calm.",
                },
                {
                    "name": "alpha",
                    "provider": "ollama",
                    "model": "gemma4:e4b",
                    "personality": "Sharp.",
                },
            ]
        )

        result = validate_scenario(scenario)

        self.assertFalse(result.is_valid)
        self.assertTrue(
            any("duplicated" in issue.message for issue in result.schema_issues)
        )

    def test_validate_scenario_compatibility_reports_unknown_provider(self) -> None:
        scenario = make_scenario(
            characters=[
                {
                    "name": "Alpha",
                    "provider": "madeup",
                    "model": "x",
                    "personality": "Calm.",
                },
                {
                    "name": "Beta",
                    "provider": "ollama",
                    "model": "gemma4:e4b",
                    "personality": "Sharp.",
                },
            ]
        )

        result = validate_scenario_compatibility(
            scenario,
            providers={"ollama": StaticProvider()},
        )

        self.assertFalse(result.is_valid)
        self.assertEqual("characters[0].provider", result.compatibility_issues[0].field)
        self.assertIn("Unsupported provider", result.compatibility_issues[0].message)

    def test_validate_scenario_compatibility_reports_missing_model(self) -> None:
        scenario = make_scenario(
            characters=[
                {
                    "name": "Alpha",
                    "provider": "ollama",
                    "model": "missing-model",
                    "personality": "Calm.",
                },
                {
                    "name": "Beta",
                    "provider": "ollama",
                    "model": "gemma4:e4b",
                    "personality": "Sharp.",
                },
            ]
        )

        result = validate_scenario_compatibility(
            scenario,
            providers={"ollama": StaticProvider()},
        )

        self.assertFalse(result.is_valid)
        self.assertEqual("characters[0].model", result.compatibility_issues[0].field)
        self.assertIn("ollama pull missing-model", result.compatibility_issues[0].suggestion)

    def test_validate_scenario_compatibility_reports_provider_unavailable(self) -> None:
        scenario = make_scenario()

        result = validate_scenario_compatibility(
            scenario,
            providers={"ollama": FailingProvider(ProviderUnavailableError("offline"))},
        )

        self.assertFalse(result.is_valid)
        self.assertEqual("providers.ollama", result.environment_issues[0].field)
        self.assertIn("Could not reach provider", result.environment_issues[0].message)
