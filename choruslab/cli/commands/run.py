"""Implementation for the `run` command."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

import typer
from rich import box
from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from choruslab.core import OrchestratorConfig, SimulationOrchestrator
from choruslab.core.color_map import build_character_color_map
from choruslab.core.state import SimulationState
from choruslab.models.character import Character
from choruslab.models.scenario import Scenario
from choruslab.providers import ProviderError, StreamChunk
from choruslab.schemas.validators import validate_scenario
from choruslab.storage import (
    TranscriptExportError,
    TranscriptResumeError,
    export_simulation_to_json,
    export_simulation_to_markdown,
    load_simulation_resume,
)
from choruslab.utils.files import ScenarioLoadError, load_scenario


def run_command(
    scenario_file: str,
    *,
    max_rounds: int | None = None,
    seed: int | None = None,
    stream: bool = False,
    show_thinking: bool = True,
    save: bool = False,
    output: Path | None = None,
    no_color: bool = False,
    review_mode: bool = False,
) -> None:
    """Run a validated scenario and print a simple transcript."""
    console = Console(no_color=no_color)
    run_state: SimulationState | None = None
    resume_run_metadata: dict[str, object] | None = None
    active_scenario_file = scenario_file

    is_transcript_input = Path(scenario_file).suffix.casefold() == ".json"

    if review_mode and not is_transcript_input:
        console.print("[red]Run failed:[/red] `resume` expects a saved `.json` transcript.")
        raise typer.Exit(code=1)

    if is_transcript_input:
        try:
            scenario, run_state, resume_run_metadata, resolved_scenario_file = load_simulation_resume(
                scenario_file
            )
        except TranscriptResumeError as exc:
            console.print(f"[red]Run failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        active_scenario_file = str(resolved_scenario_file)
    else:
        try:
            scenario = load_scenario(scenario_file)
        except ScenarioLoadError as exc:
            console.print(f"[red]Run failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    validation_result = validate_scenario(scenario)
    if not validation_result.is_valid:
        console.print("[red]Run failed: scenario validation failed.[/red]")
        for issue in validation_result.issues:
            console.print(f"- [bold]{issue.field}[/bold]: {issue.message}")
            console.print(f"  Fix: {issue.suggestion}")
        raise typer.Exit(code=1)

    scenario = _apply_run_overrides(scenario, max_rounds=max_rounds)
    run_metadata = _build_run_metadata(
        scenario,
        max_rounds=max_rounds,
        seed=seed,
        show_thinking=show_thinking,
        existing_metadata=resume_run_metadata,
        state=run_state,
    )

    orchestrator = SimulationOrchestrator(
        config=OrchestratorConfig(
            stream=stream or show_thinking,
            show_thinking=show_thinking,
        )
    )
    used_textual_ui = _should_use_textual_ui(console=console, no_color=no_color)

    if review_mode and not used_textual_ui:
        _print_loaded_transcript(console, scenario, run_state)
        return

    if used_textual_ui:
        result = _run_with_textual_ui(
            scenario,
            orchestrator=orchestrator,
            run_metadata=run_metadata,
            initial_state=run_state,
            stream=stream,
            show_thinking=show_thinking,
            scenario_file=active_scenario_file,
            save=save,
            output=output,
            start_in_review_mode=review_mode,
        )
    else:
        transcript_printer = _LiveTranscriptPrinter(
            scenario,
            console=console,
            enable_color=not no_color,
        )
        transcript_printer.activate()

        try:
            result = orchestrator.run(
                scenario,
                state=run_state,
                run_metadata=run_metadata,
                on_turn_start=transcript_printer.start_turn,
                on_stream_chunk=transcript_printer.write_chunk if (stream or show_thinking) else None,
                on_turn_complete=transcript_printer.finish_turn,
                on_stream_fallback=transcript_printer.note_fallback if (stream or show_thinking) else None,
            )
        except ProviderError as exc:
            transcript_printer.ensure_newline()
            console.print(f"[red]Run failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        except Exception as exc:
            transcript_printer.ensure_newline()
            console.print(f"[red]Run failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        finally:
            transcript_printer.close()

    failure_message = _result_failure_message(result)
    if failure_message is not None:
        if used_textual_ui:
            raise typer.Exit(code=1)
        console.print(f"[red]Run failed:[/red] {failure_message}")
        raise typer.Exit(code=1)

    if used_textual_ui:
        return

    console.print(f"Termination reason: {result.termination_reason}")

    if save or output is not None:
        try:
            export_path, export_label = _export_transcript(
                result,
                scenario_file=active_scenario_file,
                output=output,
            )
        except TranscriptExportError as exc:
            console.print(f"[red]Export failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        console.print(f"Saved {export_label} transcript: {export_path}")


def _apply_run_overrides(
    scenario: Scenario,
    *,
    max_rounds: int | None,
) -> Scenario:
    """Apply supported runtime overrides to a scenario."""
    if max_rounds is None:
        return scenario

    termination = scenario.termination.model_copy(update={"max_rounds": max_rounds})
    return scenario.model_copy(update={"termination": termination})


def _build_run_metadata(
    scenario: Scenario,
    *,
    max_rounds: int | None,
    seed: int | None,
    show_thinking: bool,
    existing_metadata: dict[str, object] | None = None,
    state: SimulationState | None = None,
) -> dict[str, object]:
    """Build run metadata that captures applied runtime overrides."""
    metadata = dict(existing_metadata or {})
    base_max_rounds = metadata.get("effective_max_rounds")
    if not isinstance(base_max_rounds, int) or base_max_rounds < 1:
        base_max_rounds = scenario.termination.max_rounds

    if state is not None:
        base_max_rounds = max(base_max_rounds, state.round_index)

    effective_max_rounds = max_rounds if max_rounds is not None else base_max_rounds

    metadata["overrides"] = {
        "max_rounds": max_rounds,
        "seed": seed,
        "show_thinking": show_thinking,
    }
    metadata["effective_max_rounds"] = effective_max_rounds
    metadata["seed"] = seed
    metadata["show_thinking"] = show_thinking
    return metadata


def _should_use_textual_ui(*, console: Console, no_color: bool) -> bool:
    """Determine whether the styled Textual UI should be used."""
    if no_color or not console.is_terminal:
        return False

    try:
        import textual  # noqa: F401
    except ImportError:
        return False

    return True


def _run_with_textual_ui(
    scenario: Scenario,
    *,
    orchestrator: SimulationOrchestrator,
    run_metadata: dict[str, object],
    initial_state: SimulationState | None,
    stream: bool,
    show_thinking: bool,
    scenario_file: str,
    save: bool,
    output: Path | None,
    start_in_review_mode: bool = False,
):
    """Run the simulation inside the Textual TUI."""
    app = _SimulationRunApp(
        scenario,
        orchestrator=orchestrator,
        run_metadata=run_metadata,
        initial_state=initial_state,
        stream=stream,
        show_thinking=show_thinking,
        scenario_file=scenario_file,
        save=save,
        output=output,
        start_in_review_mode=start_in_review_mode,
    )
    outcome = app.run()

    if outcome is None:
        raise typer.Exit(code=1)

    if outcome.error is not None:
        if isinstance(outcome.error, ProviderError):
            raise outcome.error
        raise outcome.error

    return outcome.result


def _result_failure_message(result) -> str | None:
    """Return a user-facing failure message for unsuccessful runs."""
    if result.termination_reason.startswith("provider failure threshold exceeded"):
        return result.state.last_provider_error or result.termination_reason

    if not result.transcript.turns and result.state.last_provider_error:
        return result.state.last_provider_error

    return None


def _print_loaded_transcript(
    console: Console,
    scenario: Scenario,
    state: SimulationState | None,
) -> None:
    """Print a saved transcript without starting a new run."""
    console.print(f"[bold]{scenario.title}[/bold]")

    if state is None or not state.transcript.turns:
        console.print("No transcript turns were loaded.")
        return

    current_round: int | None = None
    for turn in state.transcript.turns:
        if turn.round_index != current_round:
            console.print()
            console.print(Text(f"[Round {turn.round_index}]", style="bold"))
            console.print()
            current_round = turn.round_index

        header = Text()
        header.append(turn.speaker)
        header.append(" ")
        header.append(f"({turn.model})", style="dim")
        console.print(header)
        console.print(Padding(turn.text, (0, 0, 1, 2)))

    console.print(
        f"Loaded transcript. Next round would start at round {state.round_index}."
    )


class _LiveTranscriptPrinter:
    """Render transcript output live for both standard and streaming runs."""

    def __init__(self, scenario: Scenario, *, console: Console, enable_color: bool) -> None:
        self.console = console
        self.scenario_title = scenario.title
        self.color_map = build_character_color_map(
            scenario.characters,
            enable_color=enable_color,
        )
        self.current_round: int | None = None
        self.active_character: Character | None = None
        self.turn_has_visible_text = False
        self.thinking_has_visible_text = False
        self._status: Any | None = None
        self._fallback_notices: set[str] = set()

    def start_turn(self, character: Character, round_index: int) -> None:
        """Print the turn header before streaming content begins."""
        self.ensure_newline()

        if round_index != self.current_round:
            self.console.print()
            self.console.print(Text(f"[Round {round_index}]", style="bold"))
            self.console.print()
            self.current_round = round_index

        self.active_character = character
        self.turn_has_visible_text = False
        self.thinking_has_visible_text = False
        self._start_status(character)

    def write_chunk(self, _character: Character, chunk: StreamChunk) -> None:
        """Print a streamed text chunk."""
        if not chunk.text or self.active_character is None:
            return

        if chunk.channel == "thinking":
            if not self.thinking_has_visible_text:
                self._stop_status()
                self._print_turn_header(self.active_character)
                self.console.print("  Reasoning:", style="dim")
                self.console.print("    ", end="")
            self.console.print(chunk.text, end="")
            self.thinking_has_visible_text = True
            return

        if not self.turn_has_visible_text:
            self._stop_status()
            if self.thinking_has_visible_text:
                self.console.print()
                self.console.print()
                self.console.print("  Answer:", style="dim")
            else:
                self._print_turn_header(self.active_character)
            self.console.print("    ", end="")
        self.console.print(chunk.text, end="")
        self.turn_has_visible_text = True

    def finish_turn(self, _character: Character, text: str) -> None:
        """Finalize a turn in either standard or streaming mode."""
        if self.active_character is None:
            return

        self._stop_status()

        if self.turn_has_visible_text or self.thinking_has_visible_text:
            self.console.print()
            self.console.print()
        else:
            self._print_turn_header(self.active_character)
            self.console.print(Padding(text, (0, 0, 1, 2)))

        self.active_character = None
        self.turn_has_visible_text = False
        self.thinking_has_visible_text = False

    def note_fallback(self, character: Character) -> None:
        """Print a one-time fallback notice when streaming is unavailable."""
        provider_name = character.provider
        if provider_name in self._fallback_notices:
            return

        self.ensure_newline()
        self.console.print(
            f"[yellow]Streaming unavailable for {provider_name}; "
            "falling back to standard output.[/yellow]"
        )
        self.console.print()
        self._fallback_notices.add(provider_name)

    def ensure_newline(self) -> None:
        """Ensure the console is not left mid-line after streaming output."""
        self._stop_status()
        if self.turn_has_visible_text or self.thinking_has_visible_text:
            self.console.print()
            self.turn_has_visible_text = False
            self.thinking_has_visible_text = False
        self.active_character = None

    def _print_turn_header(self, character: Character) -> None:
        """Print the formatted header for a completed turn."""
        header = Text()
        header.append(character.name, style=self.color_map.get(character.name, ""))
        header.append(" ")
        header.append(f"({character.model})", style="dim")
        self.console.print(header)

    def _start_status(self, character: Character) -> None:
        """Start a transient loading indicator while a turn is generating."""
        if not self.console.is_terminal:
            return

        status_text = Text()
        status_text.append(character.name, style=self.color_map.get(character.name, ""))
        status_text.append(" ")
        status_text.append(f"({character.model})", style="dim")
        status_text.append(" generating...", style="dim")
        self._status = self.console.status(
            status_text,
            spinner="dots",
            spinner_style="cyan",
            transient=True,
        )
        self._status.__enter__()

    def _stop_status(self) -> None:
        """Stop any active loading indicator."""
        if self._status is None:
            return

        self._status.__exit__(None, None, None)
        self._status = None

    def activate(self) -> None:
        """Activate plain terminal output mode."""
        self.console.print(f"[bold]{self.scenario_title}[/bold]")

    def close(self) -> None:
        """Close the plain output printer."""
        self.ensure_newline()


@dataclass(slots=True)
class _TurnView:
    """Renderable state for a single turn."""

    round_index: int
    speaker: str
    model: str
    provider: str
    thinking: str = ""
    answer: str = ""
    generating: bool = True


@dataclass(slots=True)
class _TextualRunOutcome:
    """Outcome returned from the Textual application."""

    result: Any | None = None
    error: Exception | None = None


class _TextualTurnWidget:
    """Styled panel wrapper for one turn inside the Textual transcript."""

    def __init__(self, widget, turn: _TurnView, *, border_style: str, expanded: bool) -> None:
        self.widget = widget
        self.turn = turn
        self.border_style = border_style
        self.expanded = expanded

    def sync(self, turn: _TurnView, *, expanded: bool, spinner_frame: str) -> None:
        """Refresh the widget contents from the latest turn state."""
        self.turn = turn
        self.expanded = expanded
        self.widget.update(self._render(spinner_frame=spinner_frame))

    def _render(self, *, spinner_frame: str):
        """Build the Rich renderable for this turn."""
        header = Text()
        header.append(self.turn.speaker, style=self.border_style)
        header.append(" ")
        header.append(f"({self.turn.model})", style="dim")

        body_items: list[object] = []
        if self.turn.generating:
            body_items.append(Text(f"{spinner_frame} generating...", style="bold #feb601"))

        if self.turn.thinking:
            body_items.append(Text("Reasoning", style="bold #feb601"))
            body_items.append(Padding(self._thinking_text(), (0, 0, 1, 2)))

        if self.turn.answer:
            body_items.append(Text("Answer", style="bold #e95517"))
            body_items.append(Padding(self.turn.answer.strip(), (0, 0, 1, 2)))

        if not body_items:
            body_items.append(Text("Waiting for model output...", style="dim"))

        return Panel(
            Group(*body_items),
            title=header,
            border_style=self.border_style,
            box=box.ROUNDED,
            padding=(0, 1),
            style="#fafafa on #18181b",
        )

    def _thinking_text(self) -> str:
        """Return either the full reasoning block or a compact preview."""
        cleaned = self.turn.thinking.strip()
        if self.expanded:
            return cleaned

        lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
        if len(lines) <= 2:
            return cleaned

        preview = lines[-2:] if self.turn.generating else lines[:2]
        return "\n".join(preview) + "\n..."


class _SimulationRunApp:  # pragma: no cover - exercised through live terminal runs
    """Textual-powered terminal UI for live simulation runs."""

    SPINNER_FRAMES = ["|", "/", "-", "\\"]

    def __new__(
        cls,
        scenario: Scenario,
        *,
        orchestrator: SimulationOrchestrator,
        run_metadata: dict[str, object],
        initial_state: SimulationState | None,
        stream: bool,
        show_thinking: bool,
        scenario_file: str,
        save: bool,
        output: Path | None,
        start_in_review_mode: bool = False,
        stay_open_on_finish: bool = True,
    ):
        from textual.app import App, ComposeResult
        from textual.containers import VerticalScroll
        from textual.reactive import reactive
        from textual.widgets import Header, Input, Static

        class _App(App[_TextualRunOutcome]):
            CSS = """
            Screen {
                layout: vertical;
                background: #18181b;
                color: #fafafa;
            }

            Header {
                background: #27272a;
                color: #fafafa;
            }

            #transcript {
                height: 1fr;
                padding: 1 2;
                background: #09090b;
            }

            #status-bar {
                height: 1;
                padding: 0 1;
                background: #27272a;
                color: #fafafa;
            }

            #message-bar {
                min-height: 3;
                padding: 0 1;
                background: #09090b;
                color: #fafafa;
            }

            #director-input {
                height: 3;
                margin: 0 1 1 1;
                background: #18181b;
                color: #fafafa;
                border: tall #feb601;
            }

            .round-label {
                margin: 1 0 0 0;
            }

            .turn {
                margin: 0 0 1 0;
            }

            .warning {
                margin: 0 0 1 0;
            }
            """

            expanded_reasoning = reactive(False)

            BINDINGS = [
                ("ctrl+o", "toggle_reasoning", "Toggle reasoning"),
                ("a", "toggle_manual_rounds", "Manual rounds"),
                ("d", "focus_note_input", "Director note"),
                ("enter", "approve_round", "Approve round"),
                ("space", "toggle_pause", "Pause"),
                ("ctrl+n", "add_round", "Add round"),
                ("j", "save_json", "Save JSON"),
                ("m", "save_markdown", "Save Markdown"),
                ("x", "quit", "Quit"),
                ("ctrl+c", "interrupt_quit", "Quit"),
                ("end", "jump_bottom", "Bottom"),
            ]

            def __init__(self) -> None:
                super().__init__()
                self.scenario = scenario
                self.orchestrator = orchestrator
                self.run_metadata = run_metadata
                self._simulation_state = initial_state
                self.stream = stream
                self.show_thinking = show_thinking
                self.scenario_file = scenario_file
                self.auto_save = save or output is not None
                self.output = output
                self.start_in_review_mode = start_in_review_mode
                self.stay_open_on_finish = stay_open_on_finish
                configured_rounds = run_metadata.get("effective_max_rounds")
                if not isinstance(configured_rounds, int) or configured_rounds < 1:
                    configured_rounds = scenario.termination.max_rounds
                self.max_rounds_limit = configured_rounds
                self.color_map = build_character_color_map(
                    self.scenario.characters,
                    enable_color=True,
                )
                self.turn_views: list[_TurnView] = []
                self.turn_widgets: list[_TextualTurnWidget] = []
                self.current_turn: _TurnView | None = None
                self.current_widget: _TextualTurnWidget | None = None
                self._spinner_index = 0
                self._fallback_notices: set[str] = set()
                self._resume_event = threading.Event()
                self._resume_event.set()
                self._round_gate_event = threading.Event()
                self._round_gate_event.set()
                self._stop_requested = threading.Event()
                self._worker_finished = False
                self._worker_started = False
                self._exit_when_finished = False
                self._result = None
                self._error: Exception | None = None
                self._ctrl_c_armed_until = 0.0
                self._manual_round_mode = False
                self._approved_round_index = 0
                self._pending_round_index: int | None = None
                self._round_director_notes: dict[int, str] = {}
                self._mounted_director_note_rounds: set[int] = set()

            def compose(self) -> ComposeResult:
                yield Header(show_clock=False)
                yield VerticalScroll(id="transcript")
                yield Static(id="message-bar")
                yield Input(
                    placeholder="Director note for the next approved round. Press Enter to save.",
                    id="director-input",
                )
                yield Static(id="status-bar")

            def on_mount(self) -> None:
                self.title = "ChorusLab"
                self.sub_title = self.scenario.title
                self.transcript = self.query_one("#transcript", VerticalScroll)
                self.message_bar = self.query_one("#message-bar", Static)
                self.note_input = self.query_one("#director-input", Input)
                self.status_bar = self.query_one("#status-bar", Static)
                self.set_focus(self.transcript)
                self._mount_banner()
                self._mount_existing_transcript()
                if self.start_in_review_mode:
                    self._manual_round_mode = True
                    if self._can_continue_from_loaded_transcript():
                        next_round = self._next_note_round_index()
                        self._prepare_round_gate_ui(next_round)
                        self._set_message(
                            f"Transcript loaded. Round {next_round} is ready when you are.",
                            color="#feb601",
                        )
                    else:
                        self._set_message(
                            "Transcript loaded. Add a round to continue or review the conversation.",
                            color="#feb601",
                        )
                else:
                    self._set_message("Running simulation...")
                self._update_status_bar()
                self.set_interval(0.12, self._tick_spinner)
                if not self.start_in_review_mode:
                    self._start_worker()

            def on_input_submitted(self, event: Input.Submitted) -> None:
                if event.input is not self.note_input:
                    return

                note = event.value.strip()
                target_round = self._next_note_round_index()
                self.note_input.value = ""
                self.set_focus(self.transcript)

                if not note:
                    self._round_director_notes.pop(target_round, None)
                    self._set_message(
                        f"Cleared director note for round {target_round}.",
                        color="#feb601",
                    )
                else:
                    self._round_director_notes[target_round] = note
                    self._set_message(
                        f"Saved director note for round {target_round}. "
                        "Approve the round when you're ready.",
                        color="#feb601",
                    )
                self._update_status_bar()

            def action_toggle_reasoning(self) -> None:
                follow_bottom = self._should_follow_bottom()
                self.expanded_reasoning = not self.expanded_reasoning
                for turn_widget in self.turn_widgets:
                    turn_widget.sync(
                        turn_widget.turn,
                        expanded=self.expanded_reasoning,
                        spinner_frame=self._spinner_frame(),
                    )
                self._update_status_bar()
                if follow_bottom:
                    self.call_after_refresh(self._scroll_to_bottom)

            def action_jump_bottom(self) -> None:
                self._scroll_to_bottom()

            def action_toggle_manual_rounds(self) -> None:
                self._disarm_ctrl_c()
                self._manual_round_mode = not self._manual_round_mode
                if not self._manual_round_mode:
                    self._pending_round_index = None
                    self._approved_round_index = max(
                        self._approved_round_index,
                        self._current_round_index(),
                    )
                    self._round_gate_event.set()
                    self._set_message("Automatic round progression enabled.")
                else:
                    self._set_message(
                        "Manual rounds enabled. The next round will wait for approval. "
                        "Press D to add a director note, then Enter to start the round."
                    )
                self._update_status_bar()

            def action_focus_note_input(self) -> None:
                self._disarm_ctrl_c()
                self.note_input.focus()
                target_round = self._next_note_round_index()
                self._set_message(
                    f"Editing director note for round {target_round}. Press Enter to save it.",
                    color="#feb601",
                )

            def action_approve_round(self) -> None:
                if self.focused is self.note_input:
                    return
                self._disarm_ctrl_c()
                self._approve_pending_round()

            def action_toggle_pause(self) -> None:
                if self._worker_finished:
                    return

                self._disarm_ctrl_c()
                if self._resume_event.is_set():
                    self._resume_event.clear()
                    self._set_message("Simulation paused.")
                else:
                    self._resume_event.set()
                    self._set_message("Simulation resumed.")
                self._update_status_bar()

            def action_save_json(self) -> None:
                self._disarm_ctrl_c()
                self._save_transcript("json")

            def action_save_markdown(self) -> None:
                self._disarm_ctrl_c()
                self._save_transcript("markdown")

            def action_add_round(self) -> None:
                self._disarm_ctrl_c()
                if self._worker_finished and self._result is not None:
                    if self._result.termination_reason != "max rounds reached":
                        self._set_message(
                            "More rounds can only continue runs that ended on max rounds.",
                            color="#feb601",
                        )
                        self._update_status_bar()
                        return

                    self.max_rounds_limit += 1
                    self._resume_from_max_rounds()
                    return

                self.max_rounds_limit += 1
                self._set_message(
                    f"Extended run to {self.max_rounds_limit} rounds.",
                    color="#feb601",
                )
                self._update_status_bar()

            def action_interrupt_quit(self) -> None:
                now = time.monotonic()
                if now <= self._ctrl_c_armed_until:
                    self._disarm_ctrl_c()
                    self.action_quit()
                    return

                self._ctrl_c_armed_until = now + 2.5
                self._render_message(
                    "Press Ctrl+C again to quit.",
                    color="#e95517",
                    accent="#e95517",
                )
                self._update_status_bar()

            def action_quit(self) -> None:
                self._disarm_ctrl_c()
                if self._worker_finished:
                    self.exit(result=_TextualRunOutcome(result=self._result, error=self._error))
                    return

                self._exit_when_finished = True
                self._stop_requested.set()
                self._resume_event.set()
                self._render_message(
                    "Stopping run. The TUI will close when the current provider call yields.",
                    color="#e95517",
                    accent="#e95517",
                )
                self._update_status_bar()

            def _mount_banner(self) -> None:
                banner = Static(
                    Panel(
                        Text(self.scenario.title, style="bold #fafafa"),
                        border_style="#e95517",
                        box=box.ROUNDED,
                        style="#fafafa on #18181b",
                    )
                )
                self.transcript.mount(banner)

            def _mount_existing_transcript(self) -> None:
                if self._simulation_state is None or not self._simulation_state.transcript.turns:
                    return

                last_round: int | None = None
                for index, saved_turn in enumerate(self._simulation_state.transcript.turns):
                    if saved_turn.round_index != last_round:
                        round_label = Static(
                            Text(f"Round {saved_turn.round_index}", style="bold #feb601"),
                            classes="round-label",
                        )
                        self.transcript.mount(round_label)
                        self._mount_director_note(
                            saved_turn.round_index,
                            saved_turn.metadata.get("director_note", "")
                            if isinstance(saved_turn.metadata, dict)
                            else "",
                        )
                        last_round = saved_turn.round_index

                    turn = _TurnView(
                        round_index=saved_turn.round_index,
                        speaker=saved_turn.speaker,
                        model=saved_turn.model,
                        provider=saved_turn.provider,
                        answer=saved_turn.text,
                        generating=False,
                    )
                    widget = Static(classes="turn")
                    turn_widget = _TextualTurnWidget(
                        widget,
                        turn,
                        border_style="#e95517" if index % 2 == 0 else "#feb601",
                        expanded=self.expanded_reasoning,
                    )
                    turn_widget.sync(
                        turn,
                        expanded=self.expanded_reasoning,
                        spinner_frame=self._spinner_frame(),
                    )
                    self.turn_views.append(turn)
                    self.turn_widgets.append(turn_widget)
                    self.transcript.mount(widget)

            def _tick_spinner(self) -> None:
                if self.current_widget is None or self.current_turn is None:
                    return

                self._spinner_index = (self._spinner_index + 1) % len(
                    _SimulationRunApp.SPINNER_FRAMES
                )
                self.current_widget.sync(
                    self.current_turn,
                    expanded=self.expanded_reasoning,
                    spinner_frame=self._spinner_frame(),
                )
                self._update_status_bar()

            def _start_worker(self) -> None:
                if self._worker_started:
                    return

                self._worker_started = True
                threading.Thread(target=self._run_simulation, daemon=True).start()

            def _run_simulation(self) -> None:
                try:
                    result = self.orchestrator.run(
                        self.scenario,
                        state=self._simulation_state,
                        run_metadata=self.run_metadata,
                        on_turn_start=self.start_turn,
                        on_stream_chunk=self.write_chunk if (self.stream or self.show_thinking) else None,
                        on_turn_complete=self.finish_turn,
                        on_stream_fallback=self.note_fallback if (self.stream or self.show_thinking) else None,
                        should_stop=self._should_stop_requested,
                        wait_if_paused=self._wait_if_paused,
                        resolve_max_rounds=self._resolve_max_rounds,
                        wait_for_turn=self._wait_for_turn_gate,
                        resolve_turn_context=self._resolve_turn_context,
                    )
                except Exception as exc:
                    self.call_from_thread(self._finish_with_error, exc)
                    return

                self.call_from_thread(self._finish_with_result, result)

            def start_turn(self, character: Character, round_index: int) -> None:
                self.call_from_thread(self._start_turn_ui, character, round_index)

            def write_chunk(self, _character: Character, chunk: StreamChunk) -> None:
                if not chunk.text:
                    return
                self.call_from_thread(self._write_chunk_ui, chunk)

            def finish_turn(self, _character: Character, text: str) -> None:
                self.call_from_thread(self._finish_turn_ui, text)

            def note_fallback(self, character: Character) -> None:
                self.call_from_thread(self._note_fallback_ui, character.provider)

            def _start_turn_ui(self, character: Character, round_index: int) -> None:
                follow_bottom = self._should_follow_bottom()
                if not self.turn_views or self.turn_views[-1].round_index != round_index:
                    round_label = Static(
                        Text(f"Round {round_index}", style="bold #feb601"),
                        classes="round-label",
                    )
                    self.transcript.mount(round_label)
                    self._mount_director_note(
                        round_index,
                        self._round_director_notes.get(round_index, ""),
                    )

                turn = _TurnView(
                    round_index=round_index,
                    speaker=character.name,
                    model=character.model,
                    provider=character.provider,
                )
                widget = Static(classes="turn")
                turn_widget = _TextualTurnWidget(
                    widget,
                    turn,
                    border_style="#e95517" if len(self.turn_widgets) % 2 == 0 else "#feb601",
                    expanded=self.expanded_reasoning,
                )
                turn_widget.sync(
                    turn,
                    expanded=self.expanded_reasoning,
                    spinner_frame=self._spinner_frame(),
                )

                self.turn_views.append(turn)
                self.turn_widgets.append(turn_widget)
                self.current_turn = turn
                self.current_widget = turn_widget
                self.transcript.mount(widget)
                self._update_status_bar()
                if follow_bottom:
                    self.call_after_refresh(self._scroll_to_bottom)

            def _mount_director_note(self, round_index: int, note: str) -> None:
                cleaned_note = note.strip()
                if not cleaned_note or round_index in self._mounted_director_note_rounds:
                    return

                self._mounted_director_note_rounds.add(round_index)
                note_panel = Static(
                    Panel(
                        Group(
                            Text(
                                f"Director note for round {round_index}",
                                style="bold #feb601",
                            ),
                            Padding(cleaned_note, (0, 0, 0, 2)),
                        ),
                        border_style="#feb601",
                        box=box.ROUNDED,
                        style="#fafafa on #18181b",
                    ),
                    classes="warning",
                )
                self.transcript.mount(note_panel)

            def _write_chunk_ui(self, chunk: StreamChunk) -> None:
                if self.current_turn is None or self.current_widget is None:
                    return

                follow_bottom = self._should_follow_bottom()
                if chunk.channel == "thinking":
                    self.current_turn.thinking += chunk.text
                else:
                    self.current_turn.answer += chunk.text

                self.current_widget.sync(
                    self.current_turn,
                    expanded=self.expanded_reasoning,
                    spinner_frame=self._spinner_frame(),
                )
                self._update_status_bar()
                if follow_bottom:
                    self.call_after_refresh(self._scroll_to_bottom)

            def _finish_turn_ui(self, text: str) -> None:
                if self.current_turn is None or self.current_widget is None:
                    return

                follow_bottom = self._should_follow_bottom()
                if not self.current_turn.answer and text:
                    self.current_turn.answer = text
                self.current_turn.generating = False
                self.current_widget.sync(
                    self.current_turn,
                    expanded=self.expanded_reasoning,
                    spinner_frame=self._spinner_frame(),
                )
                self.current_turn = None
                self.current_widget = None
                self._update_status_bar()
                if follow_bottom:
                    self.call_after_refresh(self._scroll_to_bottom)

            def _note_fallback_ui(self, provider_name: str) -> None:
                if provider_name in self._fallback_notices:
                    return

                follow_bottom = self._should_follow_bottom()
                self._fallback_notices.add(provider_name)
                warning = Static(
                    Panel(
                        Text(
                            f"Streaming unavailable for {provider_name}; falling back to standard output.",
                            style="bold #fafafa",
                        ),
                        border_style="#feb601",
                        box=box.ROUNDED,
                        style="#fafafa on #18181b",
                    ),
                    classes="warning",
                )
                self.transcript.mount(warning)
                self._update_status_bar()
                if follow_bottom:
                    self.call_after_refresh(self._scroll_to_bottom)

            def _finish_with_result(self, result) -> None:
                self._worker_finished = True
                self._worker_started = False
                self._resume_event.set()
                self._result = result
                self._simulation_state = result.state
                self.run_metadata["effective_max_rounds"] = self.max_rounds_limit
                self._result.run_metadata["effective_max_rounds"] = self.max_rounds_limit
                self._set_message(
                    f"Finished. {result.termination_reason.capitalize()}."
                )
                if self.auto_save:
                    self._auto_save_result()
                self._update_status_bar()
                if self._exit_when_finished or not self.stay_open_on_finish:
                    self.call_after_refresh(
                        lambda: self.exit(result=_TextualRunOutcome(result=self._result, error=self._error))
                    )

            def _finish_with_error(self, error: Exception) -> None:
                self._worker_finished = True
                self._worker_started = False
                self._resume_event.set()
                self._error = error
                self._render_message(
                    f"Run failed: {error}. X quits.",
                    color="#e95517",
                    accent="#e95517",
                )
                self._update_status_bar()
                if self._exit_when_finished or not self.stay_open_on_finish:
                    self.call_after_refresh(
                        lambda: self.exit(result=_TextualRunOutcome(result=self._result, error=self._error))
                    )

            def _should_follow_bottom(self) -> bool:
                return self.transcript.scroll_y >= (self.transcript.max_scroll_y - 3)

            def _scroll_to_bottom(self) -> None:
                self.transcript.scroll_end(animate=False, immediate=True)

            def _spinner_frame(self) -> str:
                return _SimulationRunApp.SPINNER_FRAMES[self._spinner_index]

            def _should_stop_requested(self) -> bool:
                return self._stop_requested.is_set()

            def _wait_if_paused(self) -> None:
                while not self._resume_event.wait(timeout=0.1):
                    if self._stop_requested.is_set():
                        return

            def _wait_for_turn_gate(self, _character: Character, round_index: int) -> None:
                if not self._manual_round_mode or round_index <= self._approved_round_index:
                    return

                self._round_gate_event.clear()
                self.call_from_thread(self._prepare_round_gate_ui, round_index)

                while not self._round_gate_event.wait(timeout=0.1):
                    if self._stop_requested.is_set():
                        return

            def _resolve_max_rounds(self) -> int:
                return self.max_rounds_limit

            def _resolve_turn_context(
                self,
                _character: Character,
                round_index: int,
                _max_rounds: int,
            ) -> dict[str, object]:
                note = self._round_director_notes.get(round_index, "").strip()
                if not note:
                    return {}
                return {"director_note": note}

            def _prepare_round_gate_ui(self, round_index: int) -> None:
                self._pending_round_index = round_index
                note = self._round_director_notes.get(round_index, "").strip()
                if note:
                    self._set_message(
                        f"Round {round_index} is waiting. Director note loaded. "
                        "Press Enter to start or D to revise the note.",
                        color="#feb601",
                    )
                else:
                    self._set_message(
                        f"Round {round_index} is waiting. Press D to add a director note, "
                        "then Enter to start the round.",
                        color="#feb601",
                    )
                self._update_status_bar()

            def _approve_pending_round(self) -> None:
                if self._pending_round_index is None:
                    self._set_message("No round is waiting for approval.", color="#feb601")
                    return

                approved_round = self._pending_round_index
                self._approved_round_index = approved_round
                self._pending_round_index = None
                self._round_gate_event.set()
                self.set_focus(self.transcript)
                self._set_message(f"Starting round {approved_round}.", color="#feb601")
                self._update_status_bar()
                if not self._worker_started and not self._worker_finished:
                    self._start_worker()

            def _next_note_round_index(self) -> int:
                if self._pending_round_index is not None:
                    return self._pending_round_index
                if self.current_turn is not None:
                    return self.current_turn.round_index + 1
                if self._simulation_state is not None:
                    return max(1, self._simulation_state.round_index)
                if self.turn_views:
                    return self.turn_views[-1].round_index + 1
                return 1

            def _current_round_index(self) -> int:
                if self.current_turn is not None:
                    return self.current_turn.round_index
                if self._simulation_state is not None:
                    return max(1, self._simulation_state.round_index)
                if self.turn_views:
                    return self.turn_views[-1].round_index
                return 1

            def _can_continue_from_loaded_transcript(self) -> bool:
                if self._simulation_state is None:
                    return False
                return self._simulation_state.round_index <= self.max_rounds_limit

            def _set_message(self, message: str, *, color: str = "#fafafa") -> None:
                self._disarm_ctrl_c()
                self._render_message(message, color=color, accent="#feb601")

            def _render_message(
                self,
                message: str,
                *,
                color: str,
                accent: str,
            ) -> None:
                self.message_bar.update(
                    Panel(
                        Text(message, style=f"bold {color}"),
                        border_style=accent,
                        box=box.ROUNDED,
                        style="#fafafa on #18181b",
                        padding=(0, 1),
                    )
                )

            def _disarm_ctrl_c(self) -> None:
                self._ctrl_c_armed_until = 0.0

            def _resume_from_max_rounds(self) -> None:
                if self._simulation_state is None:
                    self._set_message("No simulation state is available to continue.", color="#e95517")
                    return

                self._simulation_state.clear_termination_reason()
                self._simulation_state.last_provider_error = None
                self._worker_finished = False
                self._stop_requested.clear()
                self._resume_event.set()
                self._error = None
                self._result = None
                self.run_metadata["effective_max_rounds"] = self.max_rounds_limit
                self._set_message(
                    f"Continuing run with {self.max_rounds_limit} rounds.",
                    color="#feb601",
                )
                self._update_status_bar()
                threading.Thread(target=self._run_simulation, daemon=True).start()

            def _save_transcript(self, export_format: str) -> None:
                if self._result is None:
                    self._set_message("The run has not finished yet.", color="#feb601")
                    return

                try:
                    self._result.run_metadata["effective_max_rounds"] = self.max_rounds_limit
                    export_path, export_label = _export_transcript(
                        self._result,
                        scenario_file=self.scenario_file,
                        output=_resolve_tui_output_path(self.output, export_format=export_format),
                        export_format=export_format,
                    )
                except TranscriptExportError as exc:
                    self._render_message(
                        f"Export failed: {exc}",
                        color="#e95517",
                        accent="#e95517",
                    )
                    return

                self._set_message(
                    f"Saved {export_label} transcript: {export_path}",
                    color="#feb601",
                )

            def _auto_save_result(self) -> None:
                if self._result is None:
                    return

                try:
                    self.run_metadata["effective_max_rounds"] = self.max_rounds_limit
                    self._result.run_metadata["effective_max_rounds"] = self.max_rounds_limit
                    export_path, export_label = _export_transcript(
                        self._result,
                        scenario_file=self.scenario_file,
                        output=self.output,
                    )
                except TranscriptExportError as exc:
                    self._render_message(
                        f"Auto-save failed: {exc}",
                        color="#e95517",
                        accent="#e95517",
                    )
                    return

                self._set_message(
                    f"Finished. {self._result.termination_reason.capitalize()}. "
                    f"Saved {export_label} transcript: {export_path}."
                )

            def _update_status_bar(self) -> None:
                controls: list[str] = []
                if self.show_thinking:
                    controls.append(
                        "Ctrl+O: collapse reasoning"
                        if self.expanded_reasoning
                        else "Ctrl+O: expand reasoning"
                    )
                controls.append(
                    "A: auto rounds"
                    if self._manual_round_mode
                    else "A: manual rounds"
                )
                if self._manual_round_mode:
                    controls.append("Enter: approve round")
                    controls.append("D: director note")
                controls.append("Ctrl+N: add round")
                if not self._worker_finished:
                    controls.append(
                        "Space: resume"
                        if not self._resume_event.is_set()
                        else "Space: pause"
                    )
                controls.append("J: save JSON")
                controls.append("M: save MD")
                controls.append("X: quit")
                controls.append("Ctrl+C: quit")
                controls.append("End: bottom")
                hint = " | ".join(controls)

                if self._worker_finished and self._result is not None:
                    status = f"Done | {self._result.termination_reason}"
                elif self._worker_finished and self._error is not None:
                    status = "Failed"
                elif self.current_turn is not None:
                    status = (
                        f"Round {self.current_turn.round_index} | "
                        f"{self.current_turn.speaker} generating"
                    )
                elif self.turn_views:
                    last_turn = self.turn_views[-1]
                    status = f"Round {last_turn.round_index} | {last_turn.speaker} done"
                else:
                    status = "Ready"

                if self._exit_when_finished and not self._worker_finished:
                    status = f"{status} | exiting"
                elif not self._resume_event.is_set() and not self._worker_finished:
                    status = f"{status} | paused"
                elif self._pending_round_index is not None:
                    status = f"{status} | waiting for round {self._pending_round_index}"
                elif time.monotonic() <= self._ctrl_c_armed_until:
                    status = f"{status} | Ctrl+C again to quit"

                footer = Table.grid(expand=True)
                footer.add_column(ratio=1)
                footer.add_column(justify="right", no_wrap=True)
                footer.add_row(
                    Text(hint, style="bold #fafafa"),
                    Text(status, style="bold #e95517"),
                )
                self.status_bar.update(footer)

        return _App()


def _export_transcript(
    result,
    *,
    scenario_file: str,
    output: Path | None,
    export_format: str | None = None,
) -> tuple[Path, str]:
    """Export the transcript in the format implied by the output path."""
    resolved_format = export_format or _resolve_export_format(output)

    if resolved_format == "markdown":
        path = export_simulation_to_markdown(
            result,
            scenario_path=scenario_file,
            output_path=output,
        )
        return path, "Markdown"

    path = export_simulation_to_json(
        result,
        scenario_path=scenario_file,
        output_path=output,
    )
    return path, "JSON"


def _resolve_tui_output_path(output: Path | None, *, export_format: str) -> Path | None:
    """Use the configured output path only when its suffix matches the requested export."""
    if output is None:
        return None

    suffix = output.suffix.casefold()
    if export_format == "json" and suffix in {"", ".json"}:
        return output
    if export_format == "markdown" and suffix in {".md", ".markdown"}:
        return output
    return None


def _resolve_export_format(output: Path | None) -> str:
    """Choose an export format from the provided output path."""
    if output is None:
        return "json"

    suffix = output.suffix.casefold()
    if suffix in {"", ".json"}:
        return "json"
    if suffix in {".md", ".markdown"}:
        return "markdown"

    raise TranscriptExportError(
        f"Unsupported export file extension `{output.suffix}`. Use `.json` or `.md`."
    )
