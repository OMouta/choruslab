"""CLI-level failure handling tests."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from choruslab.cli.app import app
from choruslab.schemas.validators import ValidationIssue, ValidationResult


class CliFailureTests(unittest.TestCase):
    """Ensure common failures return clear messages and non-zero exits."""

    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_validate_missing_file_exits_nonzero_with_fixable_message(self) -> None:
        result = self.runner.invoke(app, ["validate", "missing.yaml"])

        self.assertEqual(1, result.exit_code)
        self.assertIn("Scenario file not found", result.output)

    def test_validate_malformed_yaml_exits_nonzero_with_clear_error(self) -> None:
        with TemporaryDirectory() as temp_dir:
            scenario_path = Path(temp_dir) / "broken.yaml"
            scenario_path.write_text("title: [broken\n", encoding="utf-8")

            result = self.runner.invoke(app, ["validate", str(scenario_path)])

        self.assertEqual(1, result.exit_code)
        self.assertIn("Invalid YAML", result.output)

    def test_list_models_handles_ollama_down_with_actionable_suggestion(self) -> None:
        with patch("choruslab.cli.commands.list_models.OllamaProvider") as provider_cls:
            from choruslab.providers import ProviderUnavailableError

            provider_cls.return_value.list_models.side_effect = ProviderUnavailableError("offline")
            result = self.runner.invoke(app, ["list-models"])

        self.assertEqual(1, result.exit_code)
        self.assertIn("Unable to reach Ollama", result.output)
        self.assertIn("start Ollama", result.output)

    def test_validate_reports_model_missing_with_nonzero_exit(self) -> None:
        with TemporaryDirectory() as temp_dir:
            scenario_path = Path(temp_dir) / "scenario.yaml"
            scenario_path.write_text(
                "\n".join(
                    [
                        "title: Demo",
                        "description: Demo scenario",
                        "termination:",
                        "  max_rounds: 2",
                        "characters:",
                        "  - name: Alpha",
                        "    provider: ollama",
                        "    model: missing-model",
                        "    personality: Calm.",
                        "  - name: Beta",
                        "    provider: ollama",
                        "    model: gemma4:e4b",
                        "    personality: Sharp.",
                    ]
                ),
                encoding="utf-8",
            )

            compatibility_result = ValidationResult(
                compatibility_issues=[
                    ValidationIssue(
                        field="characters[0].model",
                        message="Model `missing-model` is not available from provider `ollama`.",
                        suggestion="Run `ollama pull missing-model` or update the scenario.",
                    )
                ]
            )

            with patch(
                "choruslab.cli.commands.validate.validate_scenario_compatibility",
                return_value=compatibility_result,
            ):
                result = self.runner.invoke(app, ["validate", str(scenario_path)])

        self.assertEqual(1, result.exit_code)
        self.assertIn("Provider and model compatibility issues", result.output)
        self.assertIn("missing-model", result.output)
