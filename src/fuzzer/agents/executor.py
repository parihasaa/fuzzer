"""Sends concrete Requests over the wire, tracks per-operation failure
counts behind a circuit breaker, injects diagnostic trace headers, caches
responses, and transparently refreshes credentials on 401 responses.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

import anyio
import httpx
import structlog

from fuzzer.agents.base import AgentError, BaseAgent
from fuzzer.knowledge.memory import ResponseCache
from fuzzer.models import AuthContext, AuthScheme, FuzzerState, Request, Response

logger = structlog.get_logger(agent="executor")


def _parse_retry_after(raw: Optional[str]) -> Optional[float]:
    """Parse a Retry-After header given in seconds.

    Args:
        raw: The raw header value, or None.

    Returns:
        The delay in seconds, or None if absent or not a plain number
        (HTTP-date forms are treated as unknown rather than parsed).
    """
    if raw is None:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None


def _apply_auth(request: Request) -> dict[str, str]:
    """Compute the headers an AuthContext implies for a single request.

    Args:
        request: The Request whose `auth_context` should be applied.

    Returns:
        A dict of headers to merge into the outgoing request (in addition
        to request.headers).
    """
    ctx = request.auth_context
    if ctx is None or ctx.scheme is AuthScheme.NONE:
        return {}
    if ctx.scheme is AuthScheme.API_KEY:
        import os

        header_name = os.environ.get("AUTH_API_KEY_HEADER", "X-API-Key")
        return {header_name: ctx.token or ""}
    if ctx.scheme is AuthScheme.BASIC:
        return {"Authorization": f"Basic {ctx.token}"}
    if ctx.scheme in (
        AuthScheme.BEARER,
        AuthScheme.JWT,
        AuthScheme.OAUTH2_CLIENT_CREDENTIALS,
        AuthScheme.OAUTH2_PASSWORD,
        AuthScheme.OAUTH2_AUTH_CODE_PKCE,
    ):
        return {"Authorization": f"Bearer {ctx.token}"}
    return {}


class ExecutorAgent(BaseAgent):
    """Owns the single HTTP client used to exercise the target API.

    Attributes:
        response_cache: Bounded cache of previously seen Responses, keyed
            by op_id, used by ResponseMining and the Oracle for
            replay/comparison without re-issuing requests.
        auth_refresh_callback: Optional zero-argument async callable that
            returns a freshly acquired AuthContext. Wired up by the
            orchestrator to AuthAgent.acquire_token for the currently
            active scheme -- kept as an injected callable (rather than a
            direct import of AuthAgent) so ExecutorAgent still satisfies
            the "agents must not import each other" contract while still
            being able to react to 401s.
    """

    name = "executor"
    dependencies = ["auth"]

    def __init__(
        self,
        settings: object,
        auth_refresh_callback: Optional[Callable[[], Awaitable[AuthContext]]] = None,
    ) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
            auth_refresh_callback: See class docstring.
        """
        super().__init__(settings)
        executor_cfg = (
            (getattr(settings, "agents", {}) or {}).get("executor", {}) if settings else {}
        )
        memory_cfg = (
            (getattr(settings, "knowledge", {}) or {}).get("memory", {}) if settings else {}
        )
        self._retry_max_attempts: int = executor_cfg.get("retry_max_attempts", 3)
        self._retry_backoff_seconds: float = executor_cfg.get("retry_backoff_seconds", 1)
        self._circuit_breaker_threshold: int = executor_cfg.get("circuit_breaker_threshold", 5)
        self._inject_trace_headers: bool = executor_cfg.get("inject_trace_headers", True)
        # Pacing and rate-limit handling (previously `respect_rate_limits`
        # was in the config but nothing read it).
        self._min_interval: float = float(executor_cfg.get("min_request_interval_seconds", 0.0))
        self._max_retry_after: float = float(executor_cfg.get("max_retry_after_seconds", 30))
        self._auth_failure_threshold: int = int(executor_cfg.get("auth_failure_abort_threshold", 5))
        self._last_request_ts: float = 0.0
        self._consecutive_auth_failures: int = 0
        # Set when the run should stop sending requests (a Retry-After too
        # long to wait out, or credentials that keep failing). The
        # orchestrator checks this after every send.
        self.abort_reason: Optional[str] = None

        self.response_cache = ResponseCache(
            max_size_mb=memory_cfg.get("max_response_cache_mb", 500)
        )
        self.auth_refresh_callback = auth_refresh_callback

        self._client = httpx.AsyncClient(timeout=30.0)
        self._circuit_breaker_failures: dict[str, int] = {}

    async def run(self, state: FuzzerState) -> FuzzerState:
        """No-op pass-through for the declarative pipeline.

        ExecutorAgent's real work happens via direct `send()` calls made by
        the orchestrator's iterative probing loop (Phase 2 onward), not
        through the one-shot agent pipeline -- there is no single "state in,
        state out" transformation to perform here beyond making sure state
        is returned unchanged for graph-wiring purposes.

        Args:
            state: The shared FuzzerState.

        Returns:
            The same FuzzerState, unmodified.
        """
        return state

    def _is_circuit_open(self, op_id: str) -> bool:
        """Check whether an operation's circuit breaker has tripped.

        Args:
            op_id: The operation id to check.

        Returns:
            True if consecutive failures have reached the configured
            threshold and further requests to this operation should be
            skipped.
        """
        return self._circuit_breaker_failures.get(op_id, 0) >= self._circuit_breaker_threshold

    def _record_success(self, op_id: str) -> None:
        """Reset an operation's consecutive-failure count after a success."""
        self._circuit_breaker_failures[op_id] = 0

    def _record_failure(self, op_id: str) -> None:
        """Increment an operation's consecutive-failure count."""
        self._circuit_breaker_failures[op_id] = self._circuit_breaker_failures.get(op_id, 0) + 1

    async def send(self, request: Request) -> Response:
        """Send a single Request and return the observed Response.

        Applies auth headers, injects trace headers when configured,
        retries transient network failures with linear backoff, refreshes
        credentials and retries once on a 401, and updates the circuit
        breaker + response cache before returning.

        Args:
            request: The fully-resolved Request to send.

        Returns:
            The observed Response.

        Raises:
            AgentError: If the operation's circuit breaker is open, or if
                every retry attempt fails with a network-level error.
        """
        if self.abort_reason is not None:
            raise AgentError(f"Executor aborted: {self.abort_reason}")

        if self._is_circuit_open(request.op_id):
            raise AgentError(
                f"Circuit breaker open for {request.op_id} "
                f"({self._circuit_breaker_failures[request.op_id]} consecutive failures)"
            )

        headers = dict(request.headers)
        headers.update(_apply_auth(request))
        
        if self._inject_trace_headers:
            headers["X-Fuzzer-Trace-Id"] = str(uuid.uuid4())
            headers["X-Fuzzer-Op-Id"] = request.op_id

        last_exc: Optional[Exception] = None
        refresh_attempted = False
        for attempt in range(1, self._retry_max_attempts + 1):
            if self._min_interval > 0:
                wait = self._last_request_ts + self._min_interval - time.monotonic()
                if wait > 0:
                    await anyio.sleep(wait)
            self._last_request_ts = time.monotonic()
            start = time.monotonic()
            try:
                http_response = await self._client.request(
                    request.method,
                    request.url,
                    headers=headers,
                    params=request.query_params or None,
                    json=request.body if request.body is not None else None,
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                self.logger.warning(
                    "request_attempt_failed",
                    op_id=request.op_id,
                    attempt=attempt,
                    error=str(exc),
                )
                if attempt < self._retry_max_attempts:
                    await anyio.sleep(self._retry_backoff_seconds * attempt)
                    continue
                self._record_failure(request.op_id)
                raise AgentError(
                    f"All {self._retry_max_attempts} attempts failed for {request.op_id}: {exc}"
                ) from exc

            latency_ms = (time.monotonic() - start) * 1000

            if http_response.status_code == 429:
                retry_after = _parse_retry_after(http_response.headers.get("retry-after"))
                if retry_after is not None and retry_after > self._max_retry_after:
                    # Waiting this out would stall the run (Spotify can ask
                    # for hours); stop cleanly instead of hammering the API.
                    self.abort_reason = (
                        f"rate limited: Retry-After {retry_after:.0f}s exceeds "
                        f"max_retry_after_seconds={self._max_retry_after:.0f}"
                    )
                    self.logger.warning("rate_limit_abort", op_id=request.op_id, retry_after=retry_after)
                elif attempt < self._retry_max_attempts:
                    delay = retry_after if retry_after is not None else self._retry_backoff_seconds * attempt
                    self.logger.info("rate_limited_waiting", op_id=request.op_id, delay=delay)
                    await anyio.sleep(delay)
                    continue

            if (
                http_response.status_code == 401
                and self.auth_refresh_callback is not None
                and not refresh_attempted
            ):
                self.logger.info("received_401_refreshing_auth", op_id=request.op_id)
                new_ctx = await self.auth_refresh_callback()
                request.auth_context = new_ctx
                headers.update(_apply_auth(request))
                refresh_attempted = True
                continue

            response = self._build_response(request, http_response, latency_ms)

            status = http_response.status_code
            if status == 429:
                pass  # neither a success nor a fault of this operation
            elif status == 401:
                # Still unauthorized even after a refresh attempt.
                self._record_failure(request.op_id)
                self._consecutive_auth_failures += 1
                if self._consecutive_auth_failures >= self._auth_failure_threshold:
                    self.abort_reason = (
                        f"authentication keeps failing "
                        f"({self._consecutive_auth_failures} consecutive 401 responses)"
                    )
            elif 200 <= status < 500:
                self._record_success(request.op_id)
                self._consecutive_auth_failures = 0
            else:
                self._record_failure(request.op_id)

            self.response_cache.add(response)
            return response

        # Should be unreachable: the loop above always returns or raises.
        raise AgentError(f"send() exhausted retries for {request.op_id}: {last_exc}")

    def _build_response(
        self, request: Request, http_response: httpx.Response, latency_ms: float
    ) -> Response:
        """Convert an httpx.Response into our Response model.

        Args:
            request: The originating Request.
            http_response: The raw httpx.Response.
            latency_ms: Measured wall-clock latency for this attempt.

        Returns:
            The constructed Response.
        """
        try:
            body: Any = http_response.json()
        except ValueError:
            body = http_response.text or None

        return Response(
            request_id=request.request_id,
            op_id=request.op_id,
            status_code=http_response.status_code,
            headers=dict(http_response.headers),
            body=body,
            latency_ms=latency_ms,
            timestamp=datetime.now(timezone.utc),
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()