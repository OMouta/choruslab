"""Implementation for the `list-models` command."""

from __future__ import annotations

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


def list_models_command() -> None:
    """List locally available models from Ollama."""
    try:
        provider = OllamaProvider()
        model_names = provider.list_models()
    except InvalidProviderConfigError as exc:
        console.print(f"[red]Provider configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except ProviderUnavailableError as exc:
        console.print(f"[red]Unable to reach Ollama.[/red] {exc}")
        console.print("Suggestion: start Ollama, then run `choruslab list-models` again.")
        raise typer.Exit(code=1) from exc
    except ProviderError as exc:
        console.print(f"[red]Failed to list models.[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not model_names:
        console.print("No local Ollama models were found.")
        console.print("Suggestion: pull a model first with `ollama pull <model>`.")
        return

    table = Table(title="Available Ollama Models")
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("Model", style="green")

    for index, model_name in enumerate(model_names, start=1):
        table.add_row(str(index), model_name)

    console.print(table)
