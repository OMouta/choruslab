"""Implementation for the `validate` command."""

from __future__ import annotations

import typer
from rich.console import Console

from choruslab.schemas.validators import (
    ValidationIssue,
    validate_scenario,
    validate_scenario_compatibility,
)
from choruslab.utils.files import ScenarioLoadError, load_scenario

console = Console()


def validate_command(scenario_file: str) -> None:
    """Validate a scenario file and exit non-zero on failure."""
    try:
        scenario = load_scenario(scenario_file)
    except ScenarioLoadError as exc:
        console.print(f"[red]Validation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    result = validate_scenario(scenario).merge(
        validate_scenario_compatibility(scenario)
    )
    if result.is_valid:
        console.print(
            f"[green]Scenario is valid.[/green] "
            f"Loaded '{scenario.title}' with {len(scenario.characters)} characters, "
            "and provider compatibility checks passed."
        )
        return

    console.print("[red]Scenario validation failed.[/red]")
    _print_issue_group("Schema issues", result.schema_issues)
    _print_issue_group(
        "Provider and model compatibility issues",
        result.compatibility_issues,
    )
    _print_issue_group(
        "Provider environment issues",
        result.environment_issues,
    )

    raise typer.Exit(code=1)


def _print_issue_group(title: str, issues: list[ValidationIssue]) -> None:
    """Print a validation issue group only when it has content."""
    if not issues:
        return

    console.print(f"[bold]{title}[/bold]")
    for issue in issues:
        console.print(f"- [bold]{issue.field}[/bold]: {issue.message}")
        console.print(f"  Fix: {issue.suggestion}")
