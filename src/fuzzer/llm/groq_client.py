"""Async wrapper around the Groq chat-completions API.

Groq exposes an OpenAI-compatible /openai/v1/chat/completions endpoint
(unlike Ollama's /api/generate), so this client's HTTP shape differs from
OllamaClient, but it exposes the same generate()/close() public interface
so every agent that previously took an OllamaClient can take a GroqClient
instead without further changes.

Note: Groq does not offer an embeddings endpoint, so embeddings still run
locally via sentence-transformers (see fuzzer.agents.semantic) -- this
client only covers text generation.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque

import httpx
import structlog
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = structlog.get_logger(agent="groq_client")

_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class LlmError(Exception):
    """Raised when the Groq backend cannot fulfil a generate() call."""


class TokenBudgetExceededError(Exception):
    """Raised when a single call's estimated token cost exceeds the entire
    rate limiter's per-window budget on its own.

    Deliberately NOT a subclass of LlmError and NOT included in
    generate()'s @retry policy: retrying this specific failure is pure
    waste, since the prompt doesn't get any smaller between attempts --
    it will fail identically every time. Every caller in this codebase
    already wraps generate() in a broad `except Exception`, so this still
    degrades gracefully everywhere without needing special-casing.
    """


class _SharedRateLimiter:
    """A sliding-window rate limiter shared across every GroqClient instance.

    Groq enforces two independent per-organization limits: requests per
    minute (RPM) and tokens per minute (TPM) -- exceeding either one
    triggers a 429, regardless of the other. This limiter tracks both in
    the same rolling window and blocks a new call if it would exceed
    either budget.

    Groq's free tier enforces these per-organization (not per API key,
    per client instance, or per model within the "high-quota" tier), and
    this codebase constructs many short-lived GroqClient instances (e.g.
    PayloadGenAgent builds a fresh one per field value it generates). A
    per-instance limiter would do nothing, since a new instance has no
    memory of previous instances' calls -- so the limiter state lives at
    class level instead, shared by every instance in the process.

    Attributes:
        max_per_minute: Requests allowed in any rolling window.
        max_tokens_per_minute: Estimated total tokens (prompt + completion
            budget) allowed in any rolling window.
    """

    def __init__(
        self,
        max_per_minute: int,
        max_tokens_per_minute: int = 5000,
        window_seconds: float = 60.0,
    ) -> None:
        """Initialize the limiter.

        Args:
            max_per_minute: Requests allowed in any rolling window.
            max_tokens_per_minute: Estimated tokens allowed in any rolling
                window. Defaults to 5000, a safety margin under Groq's
                6000 TPM free-tier cap for the high-quota model tier.
            window_seconds: Length of the rolling window, in seconds.
                Defaults to 60 (a true "per minute" limit); overridable
                for fast, deterministic unit testing.
        """
        self.max_per_minute = max_per_minute
        self.max_tokens_per_minute = max_tokens_per_minute
        self.window_seconds = window_seconds
        self._requests: deque[float] = deque()
        self._token_events: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, estimated_tokens: int = 0) -> None:
        """Block until sending another request would stay within both the
        request-count and token-volume budgets, then record this request.

        Args:
            estimated_tokens: Estimated total tokens (prompt + max
                completion) this call will consume, used for the TPM
                budget check.

        Raises:
            LlmError: If estimated_tokens alone exceeds the entire
                per-window token budget. No amount of waiting can ever
                satisfy that request (the whole window's budget isn't
                enough for this one call), so blocking forever would hang
                indefinitely instead of failing -- every caller in this
                codebase already wraps generate() in a try/except with a
                graceful fallback, so raising here is safe.
        """
        if estimated_tokens > self.max_tokens_per_minute:
            raise TokenBudgetExceededError(
                f"A single call needs ~{estimated_tokens} tokens, which exceeds the "
                f"entire {self.max_tokens_per_minute}-token-per-minute budget on its "
                f"own -- no amount of waiting can satisfy this. Reduce the prompt size "
                f"or max_tokens for this call, or raise max_tokens_per_minute if your "
                f"Groq tier actually supports it."
            )

        async with self._lock:
            while True:
                now = time.monotonic()
                while self._requests and now - self._requests[0] >= self.window_seconds:
                    self._requests.popleft()
                while self._token_events and now - self._token_events[0][0] >= self.window_seconds:
                    self._token_events.popleft()

                tokens_in_window = sum(tokens for _, tokens in self._token_events)
                request_ok = len(self._requests) < self.max_per_minute
                token_ok = tokens_in_window + estimated_tokens <= self.max_tokens_per_minute

                if request_ok and token_ok:
                    self._requests.append(now)
                    self._token_events.append((now, estimated_tokens))
                    return

                wait_candidates = []
                if not request_ok:
                    wait_candidates.append(self.window_seconds - (now - self._requests[0]))
                if not token_ok and self._token_events:
                    wait_candidates.append(self.window_seconds - (now - self._token_events[0][0]))
                wait_seconds = (max(wait_candidates) if wait_candidates else 1.0) + 0.05

                logger.info(
                    "groq_rate_limit_throttling",
                    wait_seconds=round(wait_seconds, 2),
                    reason="requests" if not request_ok else "tokens",
                )
                await asyncio.sleep(max(wait_seconds, 0.05))


class GroqClient:
    """Thin async client over Groq's OpenAI-compatible chat completions API.

    Attributes:
        api_key: Groq API key (from console.groq.com/keys).
        timeout: Per-request timeout in seconds.
    """

    # Shared across every instance in the process -- see _SharedRateLimiter's
    # docstring for why this must be class-level rather than per-instance.
    # Default of 25 leaves a safety margin under Groq's 30 RPM free-tier cap
    # (per-organization, not per-client-instance or per-API-key) so normal
    # jitter/latency doesn't tip a request over the edge into a 429.
    _rate_limiter = _SharedRateLimiter(max_per_minute=25)

    def __init__(self, api_key: str, timeout: float = 60.0, base_url: str = _GROQ_BASE_URL) -> None:
        """Initialize the client.

        Args:
            api_key: Groq API key.
            timeout: Per-request timeout in seconds.
            base_url: Override for testing against a local
                OpenAI-compatible mock server; defaults to Groq's real
                endpoint.
        """
        self.api_key = api_key
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )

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
        max_tokens: int = 512,
    ) -> str:
        """Generate a completion from the given Groq model.

        Args:
            model: Groq model name (e.g. "llama-3.3-70b-versatile").
            prompt: Fully rendered prompt text, sent as a single user
                message (agents in this codebase render complete prompts
                themselves via fuzzer.llm.prompts.render(), so no separate
                system message is needed here).
            temperature: Sampling temperature.
            max_tokens: Maximum number of tokens to generate.

        Returns:
            The generated text.

        Raises:
            LlmError: If Groq returns a non-2xx response or a malformed
                payload after all retries are exhausted.
        """
        # Rough token estimate (~4 chars/token, the standard rule-of-thumb
        # Groq's own docs use) plus the reserved completion budget -- good
        # enough for proactive throttling; Groq's own count is authoritative
        # and any small estimation error just means a slightly-early or
        # slightly-late throttle, not an incorrect one.
        estimated_tokens = len(prompt) // 4 + max_tokens
        await self._rate_limiter.acquire(estimated_tokens)

        try:
            response = await self._client.post(
                "/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # exc.response is always present here (this is specifically the
            # "server responded with a 4xx/5xx" exception raise_for_status
            # raises), so it's safe to log status/body for debugging.
            logger.warning(
                "groq_generate_http_error",
                status=exc.response.status_code,
                body=exc.response.text,
            )
            raise
        except httpx.HTTPError as exc:
            # Connection errors, timeouts, etc. -- these never got a
            # response at all, so exc.response does not exist; logging it
            # would itself raise AttributeError and mask the real error.
            logger.warning("groq_generate_network_error", error=str(exc))
            raise

        payload = response.json()
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"Malformed Groq chat completion response: {payload!r}") from exc

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()