"""Base provider contracts for language model integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class GenerateRequest:
    """Normalized input passed to a language model provider."""

    prompt: str
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GenerateResponse:
    """Normalized non-streaming output returned by a provider."""

    text: str
    provider: str
    model: str
    thinking: str = ""
    finish_reason: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """Normalized streaming chunk returned by a provider."""

    text: str
    channel: str = "response"
    done: bool = False
    raw: Mapping[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Base exception for provider-level failures."""


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is not reachable or ready."""


class InvalidProviderConfigError(ProviderError):
    """Raised when a provider configuration is invalid."""


class ModelNotFoundError(ProviderError):
    """Raised when a requested model is unavailable."""


class StreamingNotSupportedError(ProviderError):
    """Raised when a provider does not support streaming generation."""


@runtime_checkable
class ProviderProtocol(Protocol):
    """Runtime-checkable contract for ChorusLab providers."""

    name: str

    def is_available(self) -> bool:
        """Return whether the provider is ready to serve requests."""

    def list_models(self) -> list[str]:
        """Return model identifiers available through this provider."""

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate a complete response for a prompt."""

    def stream_generate(self, request: GenerateRequest) -> Iterator[StreamChunk]:
        """Yield response chunks for a prompt."""


class BaseProvider(ABC):
    """Abstract base class for provider implementations."""

    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether the provider is ready to serve requests."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return model identifiers available through this provider."""

    @abstractmethod
    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate a complete response for a prompt."""

    @abstractmethod
    def stream_generate(self, request: GenerateRequest) -> Iterator[StreamChunk]:
        """Yield response chunks for a prompt."""
