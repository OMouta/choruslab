"""Ollama provider implementation for MVP discovery and generation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import json
from typing import Any
from urllib.parse import urlparse

import httpx

from choruslab.providers.base import (
    BaseProvider,
    GenerateRequest,
    GenerateResponse,
    InvalidProviderConfigError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    StreamChunk,
    StreamingNotSupportedError,
)


class OllamaProvider(BaseProvider):
    """Ollama provider implementation for MVP discovery operations."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 10.0,
    ) -> None:
        self.base_url = self._normalize_base_url(base_url)
        self.timeout = timeout
        self.validate_config()

    def validate_config(self) -> None:
        """Validate provider configuration before making network calls."""
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"}:
            raise InvalidProviderConfigError(
                "Invalid Ollama base URL. Use an http:// or https:// URL, "
                f"got: {self.base_url!r}."
            )

        if not parsed.netloc:
            raise InvalidProviderConfigError(
                "Invalid Ollama base URL. Include a hostname, for example "
                "`http://localhost:11434`."
            )

        if self.timeout <= 0:
            raise InvalidProviderConfigError(
                "Invalid Ollama timeout. Use a positive number of seconds."
            )

    def is_available(self) -> bool:
        try:
            payload = self._request_json("/api/version")
        except ProviderError:
            return False

        version = payload.get("version")
        return isinstance(version, str) and bool(version.strip())

    def list_models(self) -> list[str]:
        payload = self._request_json("/api/tags")
        models = payload.get("models")

        if not isinstance(models, list):
            raise ProviderError(
                "Ollama returned an unexpected response for `/api/tags`. "
                "Expected a `models` list in the JSON payload."
            )

        names: list[str] = []
        seen: set[str] = set()

        for item in models:
            if not isinstance(item, Mapping):
                continue

            raw_name = item.get("model") or item.get("name")
            if not isinstance(raw_name, str):
                continue

            model_name = raw_name.strip()
            if not model_name or model_name in seen:
                continue

            seen.add(model_name)
            names.append(model_name)

        return names

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        if _should_use_chat_endpoint(request):
            return self._generate_via_chat(request)

        payload = self._request_json(
            "/api/generate",
            method="POST",
            json_body=self._build_generate_payload(request, stream=False),
            timeout=self._generate_timeout(),
        )

        text = payload.get("response")
        if not isinstance(text, str):
            raise ProviderError(
                "Ollama returned an unexpected response for `/api/generate`. "
                "Expected a string `response` field in the JSON payload."
            )

        model_name = payload.get("model")
        if not isinstance(model_name, str) or not model_name.strip():
            model_name = request.model

        finish_reason = payload.get("done_reason")
        if not isinstance(finish_reason, str):
            finish_reason = None

        return GenerateResponse(
            text=text,
            provider=self.name,
            model=model_name.strip(),
            finish_reason=finish_reason,
            raw=payload,
        )

    def stream_generate(self, request: GenerateRequest) -> Iterator[StreamChunk]:
        if _should_use_chat_endpoint(request):
            yield from self._stream_chat_generate(request)
            return

        self.validate_config()
        url = f"{self.base_url}/api/generate"

        try:
            with httpx.Client(
                timeout=self._generate_timeout(),
                follow_redirects=True,
            ) as client:
                with client.stream(
                    "POST",
                    url,
                    json=self._build_generate_payload(request, stream=True),
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue

                        chunk = self._decode_stream_chunk(line)
                        error_message = chunk.get("error")
                        if isinstance(error_message, str) and error_message.strip():
                            raise self._map_stream_error(error_message.strip())

                        text = chunk.get("response", "")
                        if not isinstance(text, str):
                            raise ProviderError(
                                "Ollama returned an unexpected streaming chunk from "
                                "`/api/generate`. Expected a string `response` field."
                            )

                        yield StreamChunk(
                            text=text,
                            channel="response",
                            done=bool(chunk.get("done")),
                            raw=chunk,
                        )
        except httpx.ConnectTimeout as exc:
            raise ProviderUnavailableError(
                f"Timed out connecting to Ollama at {self.base_url}. "
                "Start Ollama or check the configured base URL."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise ProviderUnavailableError(
                f"Ollama at {self.base_url} did not respond in time. "
                "Make sure the Ollama server is running and responsive."
            ) from exc
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Start Ollama and verify the host and port are correct."
            ) from exc
        except httpx.NetworkError as exc:
            raise ProviderUnavailableError(
                f"Network error while contacting Ollama at {self.base_url}: {exc}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise self._map_http_status_error(exc.response, "/api/generate") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Unexpected HTTP error while contacting Ollama at {self.base_url}: {exc}."
            ) from exc

    def _generate_via_chat(self, request: GenerateRequest) -> GenerateResponse:
        """Generate a response through Ollama's chat endpoint."""
        payload = self._request_json(
            "/api/chat",
            method="POST",
            json_body=self._build_chat_payload(request, stream=False),
            timeout=self._generate_timeout(),
        )
        message = self._extract_chat_message(payload)

        text = message.get("content")
        if not isinstance(text, str):
            raise ProviderError(
                "Ollama returned an unexpected response for `/api/chat`. "
                "Expected a string `message.content` field in the JSON payload."
            )

        thinking = message.get("thinking")
        if not isinstance(thinking, str):
            thinking = ""

        model_name = payload.get("model")
        if not isinstance(model_name, str) or not model_name.strip():
            model_name = request.model

        finish_reason = payload.get("done_reason")
        if not isinstance(finish_reason, str):
            finish_reason = None

        return GenerateResponse(
            text=text,
            provider=self.name,
            model=model_name.strip(),
            thinking=thinking,
            finish_reason=finish_reason,
            raw=payload,
        )

    def _stream_chat_generate(self, request: GenerateRequest) -> Iterator[StreamChunk]:
        """Stream a response through Ollama's chat endpoint."""
        self.validate_config()
        url = f"{self.base_url}/api/chat"

        try:
            with httpx.Client(
                timeout=self._generate_timeout(),
                follow_redirects=True,
            ) as client:
                with client.stream(
                    "POST",
                    url,
                    json=self._build_chat_payload(request, stream=True),
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue

                        chunk = self._decode_stream_chunk(line)
                        error_message = chunk.get("error")
                        if isinstance(error_message, str) and error_message.strip():
                            raise self._map_stream_error(error_message.strip())

                        message = self._extract_chat_message(chunk)

                        thinking = message.get("thinking")
                        if isinstance(thinking, str) and thinking:
                            yield StreamChunk(
                                text=thinking,
                                channel="thinking",
                                done=bool(chunk.get("done")),
                                raw=chunk,
                            )

                        content = message.get("content")
                        if isinstance(content, str) and content:
                            yield StreamChunk(
                                text=content,
                                channel="response",
                                done=bool(chunk.get("done")),
                                raw=chunk,
                            )
        except httpx.ConnectTimeout as exc:
            raise ProviderUnavailableError(
                f"Timed out connecting to Ollama at {self.base_url}. "
                "Start Ollama or check the configured base URL."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise ProviderUnavailableError(
                f"Ollama at {self.base_url} did not respond in time. "
                "Make sure the Ollama server is running and responsive."
            ) from exc
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Start Ollama and verify the host and port are correct."
            ) from exc
        except httpx.NetworkError as exc:
            raise ProviderUnavailableError(
                f"Network error while contacting Ollama at {self.base_url}: {exc}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise self._map_http_status_error(exc.response, "/api/chat") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Unexpected HTTP error while contacting Ollama at {self.base_url}: {exc}."
            ) from exc

    def _request_json(
        self,
        path: str,
        *,
        method: str = "GET",
        json_body: dict[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> dict[str, Any]:
        """Perform an HTTP request to the Ollama API and return a JSON object."""
        self.validate_config()
        url = f"{self.base_url}{path}"
        request_timeout = timeout if timeout is not None else self.timeout

        try:
            with httpx.Client(timeout=request_timeout, follow_redirects=True) as client:
                response = client.request(method=method, url=url, json=json_body)
                response.raise_for_status()
        except httpx.ConnectTimeout as exc:
            raise ProviderUnavailableError(
                f"Timed out connecting to Ollama at {self.base_url}. "
                "Start Ollama or check the configured base URL."
            ) from exc
        except httpx.ReadTimeout as exc:
            raise ProviderUnavailableError(
                f"Ollama at {self.base_url} did not respond in time. "
                "Make sure the Ollama server is running and responsive."
            ) from exc
        except httpx.ConnectError as exc:
            raise ProviderUnavailableError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Start Ollama and verify the host and port are correct."
            ) from exc
        except httpx.NetworkError as exc:
            raise ProviderUnavailableError(
                f"Network error while contacting Ollama at {self.base_url}: {exc}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise self._map_http_status_error(exc.response, path) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Unexpected HTTP error while contacting Ollama at {self.base_url}: {exc}."
            ) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(
                f"Ollama returned invalid JSON from {path}. "
                "Check that the configured base URL points to an Ollama API server."
            ) from exc

        if not isinstance(payload, dict):
            raise ProviderError(
                f"Ollama returned an unexpected JSON payload from {path}. "
                "Expected a top-level JSON object."
            )

        return payload

    def _build_generate_payload(
        self,
        request: GenerateRequest,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Build a generate payload for Ollama."""
        payload: dict[str, Any] = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": stream,
        }

        options: dict[str, Any] = {}
        metadata_options = request.metadata.get("options")
        if isinstance(metadata_options, Mapping):
            options.update(dict(metadata_options))

        if request.temperature is not None:
            options["temperature"] = request.temperature

        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens

        if options:
            payload["options"] = options

        for key in ("system", "raw", "keep_alive", "think", "format", "suffix"):
            value = request.metadata.get(key)
            if value is not None:
                payload[key] = value

        return payload

    def _build_chat_payload(
        self,
        request: GenerateRequest,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Build a chat payload for Ollama."""
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {
                    "role": "user",
                    "content": request.prompt,
                }
            ],
            "stream": stream,
        }

        options: dict[str, Any] = {}
        metadata_options = request.metadata.get("options")
        if isinstance(metadata_options, Mapping):
            options.update(dict(metadata_options))

        if request.temperature is not None:
            options["temperature"] = request.temperature

        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens

        if options:
            payload["options"] = options

        for key in ("keep_alive", "think", "format"):
            value = request.metadata.get(key)
            if value is not None:
                payload[key] = value

        return payload

    def _generate_timeout(self) -> httpx.Timeout:
        """Use a longer read timeout for model generation than for health checks."""
        return httpx.Timeout(
            connect=self.timeout,
            write=self.timeout,
            pool=self.timeout,
            read=max(self.timeout, 120.0),
        )

    def _map_http_status_error(
        self,
        response: httpx.Response,
        path: str,
    ) -> ProviderError:
        """Map HTTP status codes into ChorusLab provider errors."""
        status = response.status_code
        message = self._extract_error_message(response)

        if status == 400:
            return ProviderError(
                f"Ollama rejected the request to {path} (400 Bad Request). "
                f"{message or 'Check the request parameters and provider configuration.'}"
            )

        if status == 401:
            return ProviderUnavailableError(
                f"Ollama rejected the request to {path} (401 Unauthorized). "
                f"{message or 'Check authentication or use a local Ollama instance.'}"
            )

        if status == 403:
            return ProviderUnavailableError(
                f"Ollama rejected the request to {path} (403 Forbidden). "
                f"{message or 'Check access permissions for the configured endpoint.'}"
            )

        if status == 404:
            if path == "/api/generate":
                guidance = "Pull the model with `ollama pull` or update the scenario."
                return ModelNotFoundError(
                    "Model generation failed because the requested model was not found. "
                    f"{f'{message} ' if message else ''}{guidance}"
                )
            return ProviderUnavailableError(
                f"Ollama endpoint {path} was not found at {self.base_url} "
                "(404 Not Found). "
                f"{message or 'Check that the base URL points to an Ollama server.'}"
            )

        if status == 429:
            return ProviderUnavailableError(
                f"Ollama rate limited the request to {path} (429 Too Many Requests). "
                f"{message or 'Retry after the server has capacity again.'}"
            )

        if status in {500, 502, 503, 504}:
            return ProviderUnavailableError(
                f"Ollama failed while handling {path} ({status}). "
                f"{message or 'Make sure the Ollama server is running correctly and retry.'}"
            )

        return ProviderError(
            f"Ollama request to {path} failed with HTTP {status}. "
            f"{message or 'Check the Ollama server logs for more details.'}"
        )

    def _decode_stream_chunk(self, line: str) -> dict[str, Any]:
        """Decode a single Ollama NDJSON streaming chunk."""
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                "Ollama returned invalid streaming JSON from `/api/generate`."
            ) from exc

        if not isinstance(payload, dict):
            raise ProviderError(
                "Ollama returned an unexpected streaming payload from `/api/generate`. "
                "Expected a JSON object per line."
            )

        return payload

    def _map_stream_error(self, error_message: str) -> ProviderError:
        """Map a mid-stream error object into a ChorusLab provider error."""
        normalized = error_message.strip()
        if "not found" in normalized.casefold() and "model" in normalized.casefold():
            return ModelNotFoundError(normalized)

        if "stream" in normalized.casefold() and "not support" in normalized.casefold():
            return StreamingNotSupportedError(normalized)

        return ProviderError(normalized)

    def _extract_error_message(self, response: httpx.Response) -> str | None:
        """Extract an Ollama-style error message from a JSON response body."""
        try:
            payload = response.json()
        except ValueError:
            return None

        if not isinstance(payload, dict):
            return None

        error = payload.get("error")
        if isinstance(error, str):
            return error.strip() or None

        return None

    def _extract_chat_message(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Extract the `message` object from an Ollama chat payload."""
        message = payload.get("message")
        if not isinstance(message, Mapping):
            raise ProviderError(
                "Ollama returned an unexpected response for `/api/chat`. "
                "Expected a `message` object in the JSON payload."
            )

        return message

    def _normalize_base_url(self, base_url: str) -> str:
        """Normalize the configured base URL to a host root without `/api`."""
        normalized = base_url.strip().rstrip("/")
        if normalized.endswith("/api"):
            normalized = normalized[:-4]
        return normalized


def _should_use_chat_endpoint(request: GenerateRequest) -> bool:
    """Return whether a request should go through Ollama's chat endpoint."""
    return bool(request.metadata.get("think"))
