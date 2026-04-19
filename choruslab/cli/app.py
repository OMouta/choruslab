"""Top-level CLI application for ChorusLab."""

from __future__ import annotations

import typer
from pathlib import Path

from choruslab.cli.commands.doctor import doctor_command
from choruslab.cli.commands.list_models import list_models_command
from choruslab.cli.commands.run import run_command
from choruslab.cli.commands.validate import validate_command

app = typer.Typer(
    add_completion=False,
    help="ChorusLab CLI for local multi-agent scenario simulation.",
)


@app.command("run")
def run(
    scenario_file: str,
    max_rounds: int | None = typer.Option(
        None,
        "--max-rounds",
        min=1,
        help="Override the scenario's max rounds for this run.",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Reserved seed value for reproducibility metadata.",
    ),
    stream: bool = typer.Option(
        False,
        "--stream",
        help="Stream responses token-by-token when the provider supports it.",
    ),
    show_thinking: bool = typer.Option(
        True,
        "--show-thinking/--hide-thinking",
        help="Show Ollama reasoning traces when the model and provider expose them.",
    ),
    save: bool = typer.Option(
        False,
        "--save",
        help="Save the transcript after the run completes.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Custom output path. Use .json or .md to choose the export format.",
    ),
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="Disable ANSI color styling for transcript output.",
    ),
) -> None:
    """Run a scenario simulation."""
    run_command(
        scenario_file,
        max_rounds=max_rounds,
        seed=seed,
        stream=stream,
        show_thinking=show_thinking,
        save=save,
        output=output,
        no_color=no_color,
    )


@app.command("resume")
def resume(
    transcript_file: str,
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="Disable ANSI color styling for transcript output.",
    ),
) -> None:
    """Open a saved JSON transcript without automatically continuing the run."""
    run_command(
        transcript_file,
        no_color=no_color,
        review_mode=True,
    )


@app.command("validate")
def validate(scenario_file: str) -> None:
    """Validate a scenario file."""
    validate_command(scenario_file)


@app.command("list-models")
def list_models() -> None:
    """List models available from configured providers."""
    list_models_command()


@app.command("doctor")
def doctor() -> None:
    """Run environment diagnostics."""
    doctor_command()


def main() -> None:
    """Run the ChorusLab CLI."""
    app()


if __name__ == "__main__":
    main()
