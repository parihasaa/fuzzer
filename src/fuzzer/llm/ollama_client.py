"""Async wrapper around a local Ollama instance's HTTP endpoints.

Per Section 6.2: POSTs to /api/generate and /api/embeddings, wrapped in
exponential-backoff retries via tenacity.
"""

from __future__ import annotations

import httpx
import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = structlog.get_logger(agent="ollama_client")


class LlmError(Exception):
    """Raised when the Ollama backend cannot fulfil a generate/embed call."""


class OllamaClient:
    """Thin async client over Ollama's /api/generate and /api/embeddings.

    Attributes:
        host: Base URL of the Ollama server (e.g. "http://localhost:11434").
        timeout: Per-request timeout in seconds.
    """

    def __init__(self, host: str, timeout: float = 120.0) -> None:
        """Initialize the client.

        Args:
            host: Base URL of the Ollama server.
            timeout: Per-request timeout in seconds.
        """
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._client = httpx.AsyncClient(base_url=self.host, timeout=timeout)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, LlmError)),
    )
    async def generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> str:
        """Generate a completion from the given model.

        Args:
            model: Ollama model tag (e.g. "qwen2.5-coder:7b").
            prompt: Fully rendered prompt text.
            temperature: Sampling temperature.
            max_tokens: Maximum number of tokens to generate.
            stream: Whether to request a streamed response. Streaming
                responses are still fully drained and concatenated before
                returning, since agents consume this as a single string.

        Returns:
            The generated text.

        Raises:
            LlmError: If the Ollama server returns a non-2xx response or a
                malformed payload after all retries are exhausted.
        """
        try:
            response = await self._client.post(
                "/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": stream,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("ollama_generate_http_error", error=str(exc))
            raise

        if not stream:
            payload = response.json()
            text = payload.get("response")
            if text is None:
                raise LlmError(f"Malformed /api/generate response: {payload!r}")
            return text

        # Ollama streaming responses are newline-delimited JSON objects.
        full_text = []
        for line in response.text.splitlines():
            line = line.strip()
            if not line:
                continue
            import json

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            full_text.append(chunk.get("response", ""))
        return "".join(full_text)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, LlmError)),
    )
    async def embed(self, model: str, text: str) -> list[float]:
        """Compute an embedding vector for a piece of text.

        Args:
            model: Ollama embedding model tag (e.g. "nomic-embed-text").
            text: Text to embed.

        Returns:
            The embedding vector as a list of floats.

        Raises:
            LlmError: If the Ollama server returns a non-2xx response or a
                malformed payload after all retries are exhausted.
        """
        try:
            response = await self._client.post(
                "/api/embeddings",
                json={"model": model, "prompt": text},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("ollama_embed_http_error", error=str(exc))
            raise

        payload = response.json()
        embedding = payload.get("embedding")
        if embedding is None:
            raise LlmError(f"Malformed /api/embeddings response: {payload!r}")
        return embedding

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()