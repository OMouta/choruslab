"""Tests for Ollama provider failure handling."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import httpx

from choruslab.providers import (
    GenerateRequest,
    ModelNotFoundError,
    OllamaProvider,
    ProviderUnavailableError,
)


class _TimeoutClient:
    """HTTP client stub that raises a read timeout on request."""

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def request(self, method: str, url: str, json=None):
        request = httpx.Request(method, url)
        raise httpx.ReadTimeout("timed out", request=request)


class OllamaProviderTests(unittest.TestCase):
    """Validate provider-level HTTP error mapping."""

    def test_request_json_maps_read_timeout_to_provider_unavailable(self) -> None:
        provider = OllamaProvider(timeout=1.0)

        with patch("choruslab.providers.ollama.httpx.Client", _TimeoutClient):
            with self.assertRaises(ProviderUnavailableError) as context:
                provider._request_json("/api/version")

        self.assertIn("did not respond in time", str(context.exception))

    def test_generate_404_maps_to_model_not_found(self) -> None:
        provider = OllamaProvider()
        request = httpx.Request("POST", "http://localhost:11434/api/generate")
        response = httpx.Response(
            404,
            request=request,
            json={"error": "model 'missing-model' not found"},
        )

        error = provider._map_http_status_error(response, "/api/generate")

        self.assertIsInstance(error, ModelNotFoundError)
        self.assertIn("Pull the model", str(error))

    def test_generate_uses_chat_endpoint_for_thinking_requests(self) -> None:
        provider = OllamaProvider()
        request = GenerateRequest(
            prompt="Hello",
            model="gemma4:e4b",
            metadata={"think": True},
        )

        with patch.object(
            provider,
            "_request_json",
            return_value={
                "model": "gemma4:e4b",
                "done_reason": "stop",
                "message": {
                    "content": "Final answer.",
                    "thinking": "Reasoning trace.",
                },
            },
        ) as request_json:
            response = provider.generate(request)

        self.assertEqual("Final answer.", response.text)
        self.assertEqual("Reasoning trace.", response.thinking)
        self.assertEqual("/api/chat", request_json.call_args.kwargs["path"] if "path" in request_json.call_args.kwargs else request_json.call_args.args[0])
