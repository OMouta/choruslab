"""Turn-order and in-memory simulation orchestration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from choruslab.core.prompts import build_character_prompt
from choruslab.core.state import SimulationState
from choruslab.core.termination import (
    has_reached_max_rounds,
    should_terminate_for_failures,
)
from choruslab.models.character import Character
from choruslab.models.scenario import Scenario
from choruslab.models.transcript import Transcript
from choruslab.providers import (
    GenerateRequest,
    OllamaProvider,
    ProviderError,
    ProviderProtocol,
    StreamChunk,
    StreamingNotSupportedError,
)


class SequentialTurnSelector:
    """Fixed-order speaker selector based on scenario character order."""

    def __init__(self, characters: Sequence[Character]) -> None:
        if not characters:
            raise ValueError("Sequential turn selection requires at least one character.")
        self._characters = list(characters)

    @property
    def character_count(self) -> int:
        """Return the number of characters in the turn order."""
        return len(self._characters)

    def get_active_character(self, state: SimulationState) -> Character:
        """Return the character whose turn is currently active."""
        self._validate_index(state.active_character_index)
        return self._characters[state.active_character_index]

    def advance(self, state: SimulationState) -> Character:
        """Advance to the next speaker and update round progression."""
        self._validate_index(state.active_character_index)

        next_index = (state.active_character_index + 1) % self.character_count
        if next_index == 0:
            state.round_index += 1

        state.set_active_character(next_index)
        return self.get_active_character(state)

    def _validate_index(self, index: int) -> None:
        """Ensure the current active character index is in range."""
        if not 0 <= index < self.character_count:
            raise IndexError(
                "Active character index is out of range for the configured turn order: "
                f"{index}."
            )


@dataclass(frozen=True, slots=True)
class OrchestratorConfig:
    """Configuration for in-memory simulation runs."""

    transcript_window_size: int = 8
    provider_failure_threshold: int = 3
    stream: bool = False
    show_thinking: bool = False


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Result returned by an in-memory simulation run."""

    scenario: Scenario
    state: SimulationState
    run_metadata: dict[str, object] = field(default_factory=dict)

    @property
    def transcript(self) -> Transcript:
        """Return the transcript accumulated during the run."""
        return self.state.transcript

    @property
    def termination_reason(self) -> str:
        """Return the populated termination reason for the run."""
        return self.state.termination_reason or ""


class SimulationOrchestrator:
    """Run a scenario to completion in non-streaming mode."""

    def __init__(
        self,
        providers: Mapping[str, ProviderProtocol] | None = None,
        config: OrchestratorConfig | None = None,
    ) -> None:
        self._providers = dict(providers or {})
        self.config = config or OrchestratorConfig()

    def run(
        self,
        scenario: Scenario,
        state: SimulationState | None = None,
        run_metadata: Mapping[str, object] | None = None,
        *,
        on_turn_start: Callable[[Character, int], None] | None = None,
        on_stream_chunk: Callable[[Character, StreamChunk], None] | None = None,
        on_turn_complete: Callable[[Character, str], None] | None = None,
        on_stream_fallback: Callable[[Character], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        wait_if_paused: Callable[[], None] | None = None,
        resolve_max_rounds: Callable[[], int] | None = None,
        wait_for_turn: Callable[[Character, int], None] | None = None,
        resolve_turn_context: Callable[[Character, int, int], Mapping[str, object] | None] | None = None,
    ) -> SimulationResult:
        """Run a scenario to completion in memory."""
        run_state = state or SimulationState()
        selector = SequentialTurnSelector(scenario.characters)
        providers = self._resolve_providers(scenario)

        try:
            while not run_state.is_terminated:
                if _should_stop(should_stop):
                    run_state.set_termination_reason("manual stop")
                    break
                _wait_if_paused(wait_if_paused, should_stop)
                if _should_stop(should_stop):
                    run_state.set_termination_reason("manual stop")
                    break

                max_rounds = _resolve_max_rounds(
                    scenario.termination.max_rounds,
                    resolve_max_rounds,
                )
                if has_reached_max_rounds(run_state, max_rounds):
                    run_state.set_termination_reason("max rounds reached")
                    break

                character = selector.get_active_character(run_state)
                provider = providers[character.provider]
                if wait_for_turn is not None:
                    wait_for_turn(character, run_state.round_index)
                if _should_stop(should_stop):
                    run_state.set_termination_reason("manual stop")
                    break
                turn_context = dict(
                    resolve_turn_context(character, run_state.round_index, max_rounds) or {}
                ) if resolve_turn_context is not None else {}
                prompt = build_character_prompt(
                    scenario,
                    character,
                    run_state.transcript.turns,
                    transcript_window_size=self.config.transcript_window_size,
                    current_round=run_state.round_index,
                    max_rounds=max_rounds,
                    director_note=_resolve_director_note(turn_context),
                )

                request = GenerateRequest(
                    prompt=prompt,
                    model=character.model,
                    temperature=character.temperature,
                    max_tokens=_resolve_max_tokens(character),
                    stream=self.config.stream,
                    metadata={
                        "options": character.model_params,
                        "think": self.config.show_thinking,
                    },
                )

                try:
                    response = self._generate_turn_response(
                        provider,
                        request,
                        character,
                        run_state.round_index,
                        on_turn_start=on_turn_start,
                        on_stream_chunk=on_stream_chunk,
                        on_turn_complete=on_turn_complete,
                        on_stream_fallback=on_stream_fallback,
                        should_stop=should_stop,
                        wait_if_paused=wait_if_paused,
                    )
                except _ManualStopRequested:
                    run_state.set_termination_reason("manual stop")
                    break
                except ProviderError as exc:
                    run_state.set_last_provider_error(str(exc))
                    run_state.record_provider_failure(character.provider)
                    if should_terminate_for_failures(
                        run_state,
                        character.provider,
                        self.config.provider_failure_threshold,
                    ):
                        run_state.set_termination_reason(
                            f"provider failure threshold exceeded for {character.provider}"
                        )
                        break

                    selector.advance(run_state)
                    continue

                run_state.reset_provider_failures(character.provider)
                run_state.append_turn(
                    speaker=character.name,
                    provider=character.provider,
                    model=response.model,
                    text=sanitize_response_text(response.text),
                    metadata=_build_turn_metadata(
                        response=response,
                        turn_context=turn_context,
                    ),
                )

                selector.advance(run_state)
        except KeyboardInterrupt:
            run_state.set_termination_reason("manual interrupt")

        if not run_state.termination_reason:
            run_state.set_termination_reason("simulation completed")

        return SimulationResult(
            scenario=scenario,
            state=run_state,
            run_metadata=dict(run_metadata or {}),
        )

    def _generate_turn_response(
        self,
        provider: ProviderProtocol,
        request: GenerateRequest,
        character: Character,
        round_index: int,
        *,
        on_turn_start: Callable[[Character, int], None] | None,
        on_stream_chunk: Callable[[Character, StreamChunk], None] | None,
        on_turn_complete: Callable[[Character, str], None] | None,
        on_stream_fallback: Callable[[Character], None] | None,
        should_stop: Callable[[], bool] | None,
        wait_if_paused: Callable[[], None] | None,
    ):
        """Generate one turn, optionally streaming chunks to callbacks."""
        if not self.config.stream:
            if on_turn_start is not None:
                on_turn_start(character, round_index)

            _wait_if_paused(wait_if_paused, should_stop)
            if _should_stop(should_stop):
                raise _ManualStopRequested()

            response = provider.generate(request)
            if on_stream_chunk is not None and response.thinking:
                on_stream_chunk(
                    character,
                    StreamChunk(
                        text=response.thinking,
                        channel="thinking",
                        done=False,
                        raw=dict(response.raw),
                    ),
                )
            if on_stream_chunk is not None and response.text:
                on_stream_chunk(
                    character,
                    StreamChunk(
                        text=response.text,
                        channel="response",
                        done=True,
                        raw=dict(response.raw),
                    ),
                )
            cleaned_text = sanitize_response_text(response.text)
            if on_turn_complete is not None:
                on_turn_complete(character, cleaned_text)

            return response

        try:
            chunks = provider.stream_generate(request)
            if on_turn_start is not None:
                on_turn_start(character, round_index)
            chunk_buffer: list[str] = []
            final_raw: dict[str, object] = {}

            for chunk in chunks:
                _wait_if_paused(wait_if_paused, should_stop)
                if _should_stop(should_stop):
                    raise _ManualStopRequested()
                if chunk.channel == "response" and chunk.text:
                    chunk_buffer.append(chunk.text)
                if chunk.raw:
                    final_raw = dict(chunk.raw)
                if on_stream_chunk is not None and chunk.text:
                    on_stream_chunk(character, chunk)

            response_text = "".join(chunk_buffer)
            cleaned_text = sanitize_response_text(response_text)
            if on_turn_complete is not None:
                on_turn_complete(character, cleaned_text)

            finish_reason = final_raw.get("done_reason")
            if not isinstance(finish_reason, str):
                finish_reason = None

            model_name = final_raw.get("model")
            if not isinstance(model_name, str) or not model_name.strip():
                model_name = request.model

            from choruslab.providers import GenerateResponse

            return GenerateResponse(
                text=response_text,
                provider=provider.name,
                model=model_name.strip(),
                finish_reason=finish_reason,
                raw=final_raw,
            )
        except (StreamingNotSupportedError, NotImplementedError):
            if on_stream_fallback is not None:
                on_stream_fallback(character)

            fallback_request = GenerateRequest(
                prompt=request.prompt,
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=False,
                metadata=request.metadata,
            )
            response = provider.generate(fallback_request)
            cleaned_text = sanitize_response_text(response.text)

            if on_turn_start is not None:
                on_turn_start(character, round_index)
            _wait_if_paused(wait_if_paused, should_stop)
            if _should_stop(should_stop):
                raise _ManualStopRequested()
            if on_stream_chunk is not None and cleaned_text:
                on_stream_chunk(
                    character,
                    StreamChunk(
                        text=cleaned_text,
                        channel="response",
                        done=True,
                        raw=dict(response.raw),
                    ),
                )
            if on_turn_complete is not None:
                on_turn_complete(character, cleaned_text)

            return response

    def _resolve_providers(self, scenario: Scenario) -> dict[str, ProviderProtocol]:
        """Resolve provider instances for the providers referenced in a scenario."""
        providers = dict(self._providers)
        required_names = {character.provider for character in scenario.characters}

        for provider_name in required_names:
            if provider_name in providers:
                continue

            if provider_name == "ollama":
                providers[provider_name] = OllamaProvider()
                continue

            raise ProviderError(
                f"Unsupported provider `{provider_name}` in scenario orchestration."
            )

        return providers


def sanitize_response_text(text: str) -> str:
    """Normalize provider output before writing it to the transcript."""
    return text.strip()


def _resolve_max_tokens(character: Character) -> int | None:
    """Resolve an optional max-token override from character model params."""
    for key in ("max_tokens", "num_predict"):
        value = character.model_params.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


class _ManualStopRequested(Exception):
    """Raised when the caller requests a manual stop."""


def _should_stop(callback: Callable[[], bool] | None) -> bool:
    """Return whether the caller requested a stop."""
    return bool(callback is not None and callback())


def _wait_if_paused(
    callback: Callable[[], None] | None,
    should_stop: Callable[[], bool] | None,
) -> None:
    """Block while paused unless a stop was requested."""
    if callback is None or _should_stop(should_stop):
        return
    callback()


def _resolve_max_rounds(default: int, callback: Callable[[], int] | None) -> int:
    """Resolve the active max-rounds limit for the current loop iteration."""
    if callback is None:
        return default

    value = callback()
    if isinstance(value, int) and value > 0:
        return value
    return default


def _resolve_director_note(turn_context: Mapping[str, object]) -> str:
    """Resolve an optional director note from turn context."""
    note = turn_context.get("director_note")
    if isinstance(note, str):
        return note.strip()
    return ""


def _build_turn_metadata(
    *,
    response,
    turn_context: Mapping[str, object],
) -> dict[str, object]:
    """Build transcript metadata for a completed turn."""
    metadata: dict[str, object] = {
        "finish_reason": response.finish_reason,
        **dict(response.raw),
    }
    director_note = _resolve_director_note(turn_context)
    if director_note:
        metadata["director_note"] = director_note
    return metadata
