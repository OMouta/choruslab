"""Implementation for the `doctor` command."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import typer
from rich.console import Console
from rich.table import Table

from choruslab.providers import (
    InvalidProviderConfigError,
    OllamaProvider,
    ProviderError,
    ProviderUnavailableError,
)

console = Console()


@dataclass(frozen=True)
class DoctorCheck:
    """A single doctor diagnostic result."""

    name: str
    passed: bool
    details: str
    suggestion: str | None = None


def doctor_command() -> None:
    """Run environment diagnostics and exit non-zero on required failures."""
    checks = [
        check_ollama_reachable(),
        check_required_packages(),
        check_terminal_color_support(),
        check_output_directory_writable(),
    ]

    table = Table(title="ChorusLab Doctor")
    table.add_column("Check", style="bold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Details")

    for check in checks:
        status = "[green]PASS[/green]" if check.passed else "[red]FAIL[/red]"
        details = check.details
        if check.suggestion:
            details = f"{details} Suggestion: {check.suggestion}"
        table.add_row(check.name, status, details)

    console.print(table)

    if any(not check.passed for check in checks):
        raise typer.Exit(code=1)


def check_ollama_reachable() -> DoctorCheck:
    """Check whether Ollama is reachable through the default provider config."""
    try:
        provider = OllamaProvider()
        if provider.is_available():
            return DoctorCheck(
                name="Ollama reachable",
                passed=True,
                details=f"Connected to Ollama at {provider.base_url}.",
            )
        return DoctorCheck(
            name="Ollama reachable",
            passed=False,
            details=f"Ollama did not report as available at {provider.base_url}.",
            suggestion="Start Ollama and verify it is listening on port 11434.",
        )
    except InvalidProviderConfigError as exc:
        return DoctorCheck(
            name="Ollama reachable",
            passed=False,
            details=str(exc),
            suggestion="Fix the Ollama base URL configuration and rerun `choruslab doctor`.",
        )
    except ProviderUnavailableError as exc:
        return DoctorCheck(
            name="Ollama reachable",
            passed=False,
            details=str(exc),
            suggestion="Start Ollama and verify the configured host and port are correct.",
        )
    except ProviderError as exc:
        return DoctorCheck(
            name="Ollama reachable",
            passed=False,
            details=str(exc),
            suggestion="Check the Ollama server status and rerun the diagnostic.",
        )


def check_required_packages() -> DoctorCheck:
    """Check that the core runtime dependencies can be imported."""
    required_modules = {
        "typer": "typer",
        "rich": "rich",
        "pydantic": "pydantic",
        "PyYAML": "yaml",
        "httpx": "httpx",
    }
    missing = [
        package
        for package, module_name in required_modules.items()
        if importlib.util.find_spec(module_name) is None
    ]

    if missing:
        package_list = ", ".join(missing)
        return DoctorCheck(
            name="Required packages",
            passed=False,
            details=f"Missing Python packages: {package_list}.",
            suggestion="Install project dependencies with `py -m pip install -e .`.",
        )

    return DoctorCheck(
        name="Required packages",
        passed=True,
        details="All required Python packages are importable.",
    )


def check_terminal_color_support() -> DoctorCheck:
    """Check whether the current terminal appears to support color output."""
    color_system = console.color_system
    is_terminal = console.is_terminal
    no_color = os.getenv("NO_COLOR")
    env_color_signals = any(
        os.getenv(name) for name in ("TERM", "COLORTERM", "ANSICON", "WT_SESSION", "ConEmuANSI")
    )

    if no_color:
        return DoctorCheck(
            name="Terminal color support",
            passed=True,
            details="Color output is intentionally disabled by the `NO_COLOR` environment variable.",
            suggestion="Unset `NO_COLOR` if you want colorized transcript output.",
        )

    if is_terminal and color_system:
        return DoctorCheck(
            name="Terminal color support",
            passed=True,
            details=f"Terminal reports color support via Rich ({color_system}).",
        )

    if env_color_signals:
        return DoctorCheck(
            name="Terminal color support",
            passed=True,
            details="Color-related terminal environment variables are present.",
        )

    if os.name == "nt":
        return DoctorCheck(
            name="Terminal color support",
            passed=True,
            details=(
                "Running on Windows; ChorusLab can fall back to Colorama-backed "
                "ANSI handling when needed."
            ),
        )

    return DoctorCheck(
        name="Terminal color support",
        passed=False,
        details=(
            "The current terminal session does not report ANSI color support and "
            "no color-capable environment markers were detected."
        ),
        suggestion="Use a terminal with ANSI color support or run later with `--no-color`.",
    )


def check_output_directory_writable() -> DoctorCheck:
    """Check that the default transcript output directory is writable."""
    output_dir = Path.cwd() / "transcripts"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output_dir, prefix=".doctor-", delete=True):
            pass
    except OSError as exc:
        return DoctorCheck(
            name="Writable output directory",
            passed=False,
            details=f"Cannot write to {output_dir}: {exc.strerror or exc}.",
            suggestion="Choose a writable working directory or adjust folder permissions.",
        )

    return DoctorCheck(
        name="Writable output directory",
        passed=True,
        details=f"Transcript output directory is writable: {output_dir}.",
    )
