"""Termination helpers for simulation state."""

from __future__ import annotations

from choruslab.core.state import SimulationState


def has_reached_max_rounds(state: SimulationState, max_rounds: int) -> bool:
    """Return whether the simulation has reached its configured round limit."""
    return state.round_index > max_rounds


def should_terminate_for_failures(
    state: SimulationState,
    provider_name: str,
    failure_threshold: int,
) -> bool:
    """Return whether a provider has exceeded its allowed failure count."""
    return state.provider_failure_counts.get(provider_name, 0) >= failure_threshold
