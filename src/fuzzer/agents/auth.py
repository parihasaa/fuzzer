"""Dynamically detects and satisfies whatever authentication scheme the
target API's spec declares, including a full OAuth2 Authorization Code +
PKCE flow driven through a headless Playwright browser session.

Credentials are never hardcoded: every secret is read from environment
variables (populated via .env), per Section 0.2's "No hardcoded secrets"
constraint.
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from fuzzer.agents.base import AgentError, BaseAgent
from fuzzer.knowledge.memory import SessionCache
from fuzzer.llm.groq_client import GroqClient
from fuzzer.llm.prompts import DOM_NAVIGATION_PROMPT, extract_json, render
from fuzzer.models import AuthContext, AuthScheme, FuzzerState

logger = structlog.get_logger(agent="auth")

_SCHEME_KEYWORD_MAP: dict[str, AuthScheme] = {
    "apikey": AuthScheme.API_KEY,
    "http_basic": AuthScheme.BASIC,
    "http_bearer": AuthScheme.BEARER,
    "oauth2_clientcredentials": AuthScheme.OAUTH2_CLIENT_CREDENTIALS,
    "oauth2_password": AuthScheme.OAUTH2_PASSWORD,
    "oauth2_authorizationcode": AuthScheme.OAUTH2_AUTH_CODE_PKCE,
    "mutualtls": AuthScheme.MTLS,
}


def generate_pkce_pair() -> tuple[str, str]:
    """Generate an RFC 7636 PKCE code_verifier / code_challenge (S256) pair.

    Returns:
        A (code_verifier, code_challenge) tuple. code_verifier is a
        43-128 character URL-safe string; code_challenge is the base64url
        (no padding) SHA-256 digest of code_verifier.
    """
    code_verifier = secrets.token_urlsafe(64)[:128]
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return code_verifier, code_challenge


def _detect_scheme_from_ir(security_schemes: dict[str, dict]) -> AuthScheme:
    """Infer the primary AuthScheme from an IR's raw security_schemes block.

    Args:
        security_schemes: Raw OpenAPI securitySchemes (or Swagger 2
            securityDefinitions) mapping, as stored on IR.security_schemes.

    Returns:
        The best-guess AuthScheme. Defaults to AuthScheme.NONE if the block
        is empty or unrecognized.
    """
    if not security_schemes:
        return AuthScheme.NONE

    for scheme_def in security_schemes.values():
        stype = (scheme_def.get("type") or "").lower()
        scheme_name = (scheme_def.get("scheme") or "").lower()
        flows = scheme_def.get("flows") or {}

        if stype == "apikey":
            return AuthScheme.API_KEY
        if stype == "http" and scheme_name == "basic":
            return AuthScheme.BASIC
        if stype == "http" and scheme_name == "bearer":
            return AuthScheme.BEARER
        if stype == "oauth2":
            if "clientCredentials" in flows:
                return AuthScheme.OAUTH2_CLIENT_CREDENTIALS
            if "password" in flows:
                return AuthScheme.OAUTH2_PASSWORD
            if "authorizationCode" in flows:
                return AuthScheme.OAUTH2_AUTH_CODE_PKCE
        if stype == "mutualtls":
            return AuthScheme.MTLS

    return AuthScheme.NONE


class AuthAgent(BaseAgent):
    """Acquires and refreshes credentials for whatever scheme the target
    API requires.

    Attributes:
        session_cache: In-memory cache of previously acquired AuthContexts,
            keyed by scheme value, to avoid redundant re-authentication.
    """

    name = "auth"
    dependencies = ["spec_parser"]

    def __init__(self, settings: object) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings.
        """
        super().__init__(settings)
        self.session_cache = SessionCache()
        # The scheme/mode actually in force, remembered so a 401 can be
        # answered by re-acquiring the *same kind* of credential (the old
        # code looked this up under a cache key nothing ever wrote, so
        # every refresh silently degraded to AuthScheme.NONE).
        self._active_scheme: AuthScheme = AuthScheme.NONE
        self._active_mode: str = "auto"
        self.current_context: Optional[AuthContext] = None
        # Consecutive PROACTIVE refresh failures (ensure_fresh), tracked
        # separately from ExecutorAgent's own consecutive-401 counter: a
        # login_endpoint setup with a short AUTH_LOGIN_ASSUMED_TTL_SECONDS
        # (see _acquire_via_login_endpoint) calls ensure_fresh, and
        # therefore re-logs in, before nearly every request by design. If
        # the login endpoint starts rejecting those credentials for good
        # (expired for real, or -- the case this was added for --
        # genuinely changed by a reset_password/change_email request
        # probed earlier in the same run), every remaining request in the
        # run would otherwise retry and fail this same doomed login one
        # request at a time, all the way to the end, with the run never
        # stopping and `stopped_early` misreported as False. Once this
        # crosses `_refresh_give_up_threshold`, `should_give_up()` reports
        # true so the orchestrator can abort cleanly instead.
        self._consecutive_refresh_failures: int = 0
        self._refresh_give_up_threshold: int = int(
            (getattr(self.settings, "agents", {}) or {}).get("auth", {}).get(
                "proactive_refresh_give_up_after", 3
            )
            if self.settings
            else 3
        )

    async def run(self, state: FuzzerState) -> FuzzerState:
        """Detect the target's auth scheme and populate state.auth_context.

        Args:
            state: The shared FuzzerState (state.ir must already be set by
                SpecParserAgent).

        Returns:
            The updated FuzzerState with `auth_context` populated. If the
            API requires no authentication, auth_context.scheme is set to
            AuthScheme.NONE rather than left as None, so downstream agents
            can rely on it always being present after this agent runs.

        Raises:
            AgentError: If state.ir is missing, or if token acquisition
                fails for a scheme that requires credentials.
        """
        if state.ir is None:
            raise AgentError("AuthAgent requires state.ir to be set by SpecParserAgent first")

        mode = os.environ.get("AUTH_MODE", "auto").strip().lower()
        scheme = self._scheme_for_mode(mode, state.ir.security_schemes)
        self._active_mode = mode
        self._active_scheme = scheme
        supported = set(
            (getattr(self.settings, "agents", {}) or {}).get("auth", {}).get("supported_schemes", [])
        ) if self.settings else set()

        if scheme is not AuthScheme.NONE and supported and scheme.value not in supported:
            self.logger.warning("auth_scheme_not_in_supported_list", scheme=scheme.value)

        cached = self.session_cache.get(scheme.value)
        if cached is not None and not self._is_expiring_soon(cached):
            state.auth_context = cached
            return state

        auth_context = await self.acquire_token(scheme)
        self.session_cache.set(scheme.value, auth_context)
        self.current_context = auth_context
        state.auth_context = auth_context
        return state

    # -- Mode selection and refresh ---------------------------------------

    @staticmethod
    def _scheme_for_mode(mode: str, security_schemes: dict[str, dict]) -> AuthScheme:
        """Pick the AuthScheme to satisfy, honouring the AUTH_MODE override.

        Args:
            mode: Value of AUTH_MODE: "auto" (default; infer from the spec),
                "client_credentials", "refresh_token" (a pre-obtained
                refresh token, no browser), or "static_token" (a pre-
                obtained access token, no refresh).
            security_schemes: The IR's raw securitySchemes block.

        Returns:
            The AuthScheme to use. For "refresh_token" the enum value
            OAUTH2_AUTH_CODE_PKCE is reused so ExecutorAgent attaches the
            token as a bearer header exactly as before.

        Raises:
            AgentError: If mode is not recognised.
        """
        if mode == "auto":
            return _detect_scheme_from_ir(security_schemes)
        if mode == "client_credentials":
            return AuthScheme.OAUTH2_CLIENT_CREDENTIALS
        if mode == "refresh_token":
            return AuthScheme.OAUTH2_AUTH_CODE_PKCE
        if mode in ("static_token", "login_endpoint"):
            return AuthScheme.BEARER
        raise AgentError(
            f"Unknown AUTH_MODE '{mode}' (expected auto, client_credentials, refresh_token, "
            "static_token, login_endpoint)"
        )

    async def acquire_second_identity(self) -> Optional[AuthContext]:
        """Acquire a SECOND set of credentials, for BOLA/IDOR probing.

        Entirely separate from the run's main identity (acquire_token /
        refresh_current): a resource created or owned under the primary
        identity is later requested again using whatever this returns, to
        check that the API refuses it. Reads AUTH2_* env vars, mirroring
        AUTH_*:
          AUTH2_MODE=client_credentials | refresh_token | static_token
          AUTH2_CLIENT_ID / AUTH2_CLIENT_SECRET (falls back to AUTH_CLIENT_ID
            / AUTH_CLIENT_SECRET if unset -- useful when both identities are
            users of the same OAuth client)
          AUTH2_TOKEN_URL (falls back to AUTH_TOKEN_URL)
          AUTH2_REFRESH_TOKEN (for refresh_token mode -- a SEPARATE account's
            refresh token; get one with scripts/spotify_get_refresh_token.py
            logged in as a second throwaway user)
          AUTH2_STATIC_TOKEN (for static_token mode)

        Returns:
            The second identity's AuthContext, or None if AUTH2_MODE isn't
            set at all (the orchestrator then skips BOLA probing entirely
            rather than treating a config problem as "no vulnerabilities
            found").

        Raises:
            AgentError: If AUTH2_MODE is set but the fields that mode needs
                are missing, or the mode name isn't recognised.
        """
        mode = os.environ.get("AUTH2_MODE", "").strip().lower()
        if not mode:
            return None

        if mode == "static_token":
            token = os.environ.get("AUTH2_STATIC_TOKEN", "").strip()
            if not token:
                raise AgentError("AUTH2_STATIC_TOKEN is required when AUTH2_MODE=static_token")
            return AuthContext(scheme=AuthScheme.BEARER, token=token)

        if mode == "login_endpoint":
            # Mirrors _acquire_via_login_endpoint, with AUTH2_* in place of
            # AUTH_* (falling back to the shared AUTH_LOGIN_URL/field-name
            # settings, since those rarely differ between two identities on
            # the SAME API -- only the credentials usually do).
            url = os.environ.get("AUTH2_LOGIN_URL") or os.environ.get("AUTH_LOGIN_URL", "")
            username = os.environ.get("AUTH2_USERNAME", "")
            password = os.environ.get("AUTH2_PASSWORD", "")
            if not url or not username or not password:
                raise AgentError(
                    "AUTH2_LOGIN_URL (or AUTH_LOGIN_URL), AUTH2_USERNAME and AUTH2_PASSWORD are "
                    "required when AUTH2_MODE=login_endpoint"
                )
            username_field = os.environ.get("AUTH2_LOGIN_USERNAME_FIELD") or os.environ.get(
                "AUTH_LOGIN_USERNAME_FIELD", "username"
            )
            password_field = os.environ.get("AUTH2_LOGIN_PASSWORD_FIELD") or os.environ.get(
                "AUTH_LOGIN_PASSWORD_FIELD", "password"
            )
            token_field = os.environ.get("AUTH2_LOGIN_TOKEN_FIELD") or os.environ.get(
                "AUTH_LOGIN_TOKEN_FIELD", "auth_token"
            )
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        url, json={username_field: username, password_field: password}
                    )
                    response.raise_for_status()
                    data = response.json()
            except httpx.HTTPError as exc:
                raise AgentError(f"Second-identity login endpoint {url} failed: {exc}") from exc
            node: Any = data
            for part in token_field.split("."):
                if not isinstance(node, dict) or part not in node:
                    raise AgentError(f"Second-identity login response had no field '{token_field}'")
                node = node[part]
            if not isinstance(node, str):
                raise AgentError(f"Second-identity login response field '{token_field}' was not a string")
            # No expiry tracking here (BOLA probing is a one-shot pass near
            # the end of the run, not something that needs proactive
            # refresh) -- if the second identity's token has also expired
            # by then, the probes will cleanly 401 rather than silently
            # succeeding, so a short-lived token fails safe either way.
            return AuthContext(scheme=AuthScheme.BEARER, token=node)

        token_url = os.environ.get("AUTH2_TOKEN_URL") or os.environ.get("AUTH_TOKEN_URL")
        client_id = os.environ.get("AUTH2_CLIENT_ID") or os.environ.get("AUTH_CLIENT_ID")
        client_secret = os.environ.get("AUTH2_CLIENT_SECRET") or os.environ.get("AUTH_CLIENT_SECRET")

        if mode == "client_credentials":
            if not token_url or not client_id or not client_secret:
                raise AgentError(
                    "AUTH2_TOKEN_URL, AUTH2_CLIENT_ID and AUTH2_CLIENT_SECRET (or their AUTH_* "
                    "fallbacks) are required when AUTH2_MODE=client_credentials"
                )
            payload = await self._post_token_endpoint(
                token_url, {"grant_type": "client_credentials"}, basic_auth=(client_id, client_secret)
            )
            return self._auth_context_from_token_payload(AuthScheme.OAUTH2_CLIENT_CREDENTIALS, payload)

        if mode == "refresh_token":
            refresh_token = os.environ.get("AUTH2_REFRESH_TOKEN", "").strip()
            if not token_url or not client_id or not refresh_token:
                raise AgentError(
                    "AUTH2_TOKEN_URL, AUTH2_CLIENT_ID and AUTH2_REFRESH_TOKEN are required when "
                    "AUTH2_MODE=refresh_token"
                )
            form = {"grant_type": "refresh_token", "refresh_token": refresh_token}
            basic_auth: Optional[tuple[str, str]] = None
            if client_secret:
                basic_auth = (client_id, client_secret)
            else:
                form["client_id"] = client_id
            payload = await self._post_token_endpoint(token_url, form, basic_auth=basic_auth)
            return self._auth_context_from_token_payload(AuthScheme.OAUTH2_AUTH_CODE_PKCE, payload)

        raise AgentError(
            f"Unknown AUTH2_MODE '{mode}' (expected client_credentials, refresh_token, static_token)"
        )

    async def refresh_current(self) -> AuthContext:
        """Re-acquire credentials of the kind already in use.

        Wired to ExecutorAgent as its 401 callback. For a refresh-token
        setup this exchanges the refresh token (adopting a rotated one if
        the server returns it); for client credentials it simply requests
        a new token.

        Returns:
            The fresh AuthContext (also stored as `current_context`).

        Raises:
            AgentError: If the refresh itself fails.
        """
        ctx = await self.acquire_token(self._active_scheme)
        self.session_cache.set(self._active_scheme.value, ctx)
        self.current_context = ctx
        return ctx

    async def ensure_fresh(self, state: FuzzerState) -> None:
        """Make sure state.auth_context is usable before the next request.

        Adopts a newer context produced by a 401-triggered refresh, and
        proactively refreshes when the token is within the configured
        margin of expiring. Failures are logged, not raised, so a flaky
        token endpoint cannot crash a long run (the executor's 401 handling
        remains as a second line of defence).

        Args:
            state: The shared FuzzerState; `auth_context` is updated in
                place.
        """
        if self.current_context is not None and self.current_context is not state.auth_context:
            state.auth_context = self.current_context
        ctx = state.auth_context
        if ctx is None or ctx.scheme is AuthScheme.NONE or ctx.expires_at is None:
            return
        if self._is_expiring_soon(ctx):
            try:
                state.auth_context = await self.refresh_current()
                self.logger.info("auth_token_refreshed_proactively")
                self._consecutive_refresh_failures = 0
            except Exception as exc:  # noqa: BLE001 - never crash the run on refresh
                self._consecutive_refresh_failures += 1
                self.logger.warning(
                    "auth_proactive_refresh_failed",
                    error=str(exc),
                    consecutive_failures=self._consecutive_refresh_failures,
                )

    def should_give_up(self) -> bool:
        """Has proactive refresh failed enough consecutive times that
        further requests this run are certain to fail too?

        Intended to be checked by the orchestrator right after
        `ensure_fresh`, so a permanently-broken login (as opposed to one
        flaky attempt) stops the run cleanly via the same
        `executor.abort_reason` mechanism already used for rate-limit and
        repeated-401 aborts, rather than letting every remaining operation
        individually discover the same failure one request at a time.

        Returns:
            True once consecutive proactive-refresh failures reach
            `proactive_refresh_give_up_after` (default 3).
        """
        return self._consecutive_refresh_failures >= self._refresh_give_up_threshold

    def _is_expiring_soon(self, ctx: AuthContext) -> bool:
        """Check whether a cached AuthContext is within its refresh margin.

        Args:
            ctx: The cached AuthContext.

        Returns:
            True if the token has no expiry, is already expired, or is
            within `token_refresh_margin_seconds` of expiring.
        """
        if ctx.expires_at is None:
            return False
        margin = (
            (getattr(self.settings, "agents", {}) or {}).get("auth", {}).get(
                "token_refresh_margin_seconds", 60
            )
            if self.settings
            else 60
        )
        return datetime.now(timezone.utc) + timedelta(seconds=margin) >= ctx.expires_at

    async def acquire_token(self, scheme: AuthScheme) -> AuthContext:
        """Acquire a fresh AuthContext for the given scheme.

        Args:
            scheme: Which authentication scheme to satisfy.

        Returns:
            A populated AuthContext.

        Raises:
            AgentError: If required environment variables are missing, or
                if the token endpoint / browser flow fails.
        """
        if scheme is AuthScheme.NONE:
            return AuthContext(scheme=AuthScheme.NONE)
        if scheme is AuthScheme.API_KEY:
            return self._acquire_api_key()
        if scheme is AuthScheme.BASIC:
            return self._acquire_basic()
        if scheme in (AuthScheme.BEARER, AuthScheme.JWT):
            # AUTH_MODE, when set explicitly, always wins -- a leftover
            # AUTH_STATIC_TOKEN from an earlier setup (easy to forget to
            # delete rather than comment out) must NOT silently override an
            # explicit AUTH_MODE=login_endpoint, or every login_endpoint run
            # quietly reverts to the old dead/stale token with no error at
            # all. Only in "auto" (no AUTH_MODE set) does a present
            # AUTH_STATIC_TOKEN win, for backward compatibility with a setup
            # that never declared AUTH_MODE to begin with.
            if self._active_mode == "login_endpoint":
                return await self._acquire_via_login_endpoint()
            if self._active_mode == "static_token" or (
                self._active_mode == "auto" and os.environ.get("AUTH_STATIC_TOKEN")
            ):
                token = os.environ.get("AUTH_STATIC_TOKEN", "").strip()
                if not token:
                    raise AgentError("AUTH_STATIC_TOKEN is required when AUTH_MODE=static_token")
                return AuthContext(scheme=AuthScheme.BEARER, token=token)
            return await self._acquire_via_login_endpoint()
        if scheme is AuthScheme.OAUTH2_CLIENT_CREDENTIALS:
            return await self._acquire_oauth2_client_credentials()
        if scheme is AuthScheme.OAUTH2_PASSWORD:
            return await self._acquire_oauth2_password()
        if scheme is AuthScheme.OAUTH2_AUTH_CODE_PKCE:
            if self._active_mode == "refresh_token" or os.environ.get("AUTH_REFRESH_TOKEN"):
                return await self._acquire_oauth2_refresh()
            return await self._acquire_oauth2_pkce()
        if scheme is AuthScheme.MTLS:
            return self._acquire_mtls()
        raise AgentError(f"Unsupported auth scheme: {scheme}")

    # -- Simple, non-network schemes -----------------------------------

    def _acquire_api_key(self) -> AuthContext:
        """Build an AuthContext from the AUTH_API_KEY environment variable.

        Returns:
            An AuthContext carrying the raw API key as `token`.

        Raises:
            AgentError: If AUTH_API_KEY is not set.
        """
        api_key = os.environ.get("AUTH_API_KEY")
        if not api_key:
            raise AgentError("AUTH_API_KEY environment variable is required for api_key auth")
        return AuthContext(scheme=AuthScheme.API_KEY, token=api_key)

    def _acquire_basic(self) -> AuthContext:
        """Build an AuthContext from AUTH_USERNAME / AUTH_PASSWORD.

        Returns:
            An AuthContext whose `token` is the base64 "user:pass" string
            (the raw base64 payload of an HTTP Basic Authorization header,
            without the "Basic " prefix -- ExecutorAgent adds that prefix).

        Raises:
            AgentError: If AUTH_USERNAME or AUTH_PASSWORD is not set.
        """
        username = os.environ.get("AUTH_USERNAME")
        password = os.environ.get("AUTH_PASSWORD")
        if not username or not password:
            raise AgentError("AUTH_USERNAME and AUTH_PASSWORD are required for basic auth")
        raw = f"{username}:{password}".encode("utf-8")
        return AuthContext(scheme=AuthScheme.BASIC, token=base64.b64encode(raw).decode("ascii"))

    def _acquire_mtls(self) -> AuthContext:
        """Build an AuthContext for mutual TLS.

        Returns:
            An AuthContext whose scopes carry the client cert/key paths
            (AUTH_MTLS_CERT / AUTH_MTLS_KEY) so ExecutorAgent can configure
            httpx's client-cert support when constructing its connection.

        Raises:
            AgentError: If AUTH_MTLS_CERT or AUTH_MTLS_KEY is not set.
        """
        cert_path = os.environ.get("AUTH_MTLS_CERT")
        key_path = os.environ.get("AUTH_MTLS_KEY")
        if not cert_path or not key_path:
            raise AgentError("AUTH_MTLS_CERT and AUTH_MTLS_KEY are required for mTLS auth")
        return AuthContext(scheme=AuthScheme.MTLS, scopes=[cert_path, key_path])

    # -- Token-endpoint based schemes ------------------------------------

    @retry(reraise=True, stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    async def _post_token_endpoint(
        self,
        token_url: str,
        data: dict[str, str],
        basic_auth: Optional[tuple[str, str]] = None,
    ) -> dict[str, Any]:
        """POST to an OAuth2-style token endpoint and return the JSON body.

        Args:
            token_url: The token endpoint URL.
            data: Form-encoded POST body.
            basic_auth: Optional (client_id, client_secret) sent as an HTTP
                Basic Authorization header, the form RFC 6749 recommends
                and Spotify documents for confidential clients.

        Returns:
            The parsed JSON response.

        Raises:
            AgentError: If the endpoint returns a non-2xx response or an
                unparsable body, after retries are exhausted.
        """
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(token_url, data=data, auth=basic_auth)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as exc:
            # Never include `data` here: it can carry secrets/refresh tokens.
            raise AgentError(f"Token endpoint {token_url} failed: {exc}") from exc

    async def _acquire_oauth2_client_credentials(self) -> AuthContext:
        """Perform the OAuth2 client_credentials grant.

        Returns:
            An AuthContext populated from the token response.

        Raises:
            AgentError: If required environment variables are missing.
        """
        token_url = os.environ.get("AUTH_TOKEN_URL")
        client_id = os.environ.get("AUTH_CLIENT_ID")
        client_secret = os.environ.get("AUTH_CLIENT_SECRET")
        if not token_url or not client_id or not client_secret:
            raise AgentError(
                "AUTH_TOKEN_URL, AUTH_CLIENT_ID, AUTH_CLIENT_SECRET are required "
                "for oauth2_client_credentials"
            )
        payload = await self._post_token_endpoint(
            token_url,
            {"grant_type": "client_credentials"},
            basic_auth=(client_id, client_secret),
        )
        return self._auth_context_from_token_payload(
            AuthScheme.OAUTH2_CLIENT_CREDENTIALS, payload
        )

    async def _acquire_oauth2_password(self) -> AuthContext:
        """Perform the OAuth2 resource-owner password-credentials grant.

        Returns:
            An AuthContext populated from the token response.

        Raises:
            AgentError: If required environment variables are missing.
        """
        token_url = os.environ.get("AUTH_TOKEN_URL")
        username = os.environ.get("AUTH_USERNAME")
        password = os.environ.get("AUTH_PASSWORD")
        client_id = os.environ.get("AUTH_CLIENT_ID", "")
        if not token_url or not username or not password:
            raise AgentError(
                "AUTH_TOKEN_URL, AUTH_USERNAME, AUTH_PASSWORD are required for oauth2_password"
            )
        payload = await self._post_token_endpoint(
            token_url,
            {
                "grant_type": "password",
                "username": username,
                "password": password,
                "client_id": client_id,
            },
        )
        return self._auth_context_from_token_payload(AuthScheme.OAUTH2_PASSWORD, payload)

    def _auth_context_from_token_payload(
        self, scheme: AuthScheme, payload: dict[str, Any]
    ) -> AuthContext:
        """Build an AuthContext from a standard OAuth2 token response body.

        Args:
            scheme: The AuthScheme this token was acquired for.
            payload: The JSON body returned by the token endpoint.

        Returns:
            The constructed AuthContext, with expires_at computed from
            "expires_in" (seconds) when present.
        """
        expires_at = None
        if "expires_in" in payload:
            try:
                expires_at = datetime.now(timezone.utc) + timedelta(seconds=float(payload["expires_in"]))
            except (TypeError, ValueError):
                expires_at = None
        return AuthContext(
            scheme=scheme,
            token=payload.get("access_token"),
            refresh_token=payload.get("refresh_token"),
            expires_at=expires_at,
            scopes=(payload.get("scope", "") or "").split() if isinstance(payload.get("scope"), str) else [],
        )

    async def _acquire_oauth2_refresh(self) -> AuthContext:
        """Obtain an access token from a refresh token (no browser involved).

        The refresh token comes from the last context (so a rotated token
        is used on the next refresh) or, the first time, from
        AUTH_REFRESH_TOKEN. Obtain one once with
        scripts/spotify_get_refresh_token.py.

        Returns:
            An AuthContext populated from the token response; if the
            server did not rotate the refresh token, the previous one is
            carried forward so later refreshes keep working.

        Raises:
            AgentError: If AUTH_TOKEN_URL, AUTH_CLIENT_ID or a refresh
                token is missing, or the token endpoint rejects it.
        """
        token_url = os.environ.get("AUTH_TOKEN_URL")
        client_id = os.environ.get("AUTH_CLIENT_ID")
        client_secret = os.environ.get("AUTH_CLIENT_SECRET")
        refresh_token = (
            self.current_context.refresh_token if self.current_context else None
        ) or os.environ.get("AUTH_REFRESH_TOKEN")
        if not token_url or not client_id or not refresh_token:
            raise AgentError(
                "AUTH_TOKEN_URL, AUTH_CLIENT_ID and AUTH_REFRESH_TOKEN are required for refresh_token mode"
            )
        form = {"grant_type": "refresh_token", "refresh_token": refresh_token}
        basic_auth: Optional[tuple[str, str]] = None
        if client_secret:
            basic_auth = (client_id, client_secret)
        else:
            form["client_id"] = client_id  # public client / PKCE flow
        payload = await self._post_token_endpoint(token_url, form, basic_auth=basic_auth)
        ctx = self._auth_context_from_token_payload(AuthScheme.OAUTH2_AUTH_CODE_PKCE, payload)
        if not ctx.refresh_token:
            ctx.refresh_token = refresh_token
        return ctx

    async def _acquire_via_login_endpoint(self) -> AuthContext:
        """Log in to a plain JSON username/password endpoint for a fresh token.

        For APIs like VAmPI, whose login is a simple
        POST {"username": ..., "password": ...} -> {"auth_token": "..."}
        rather than real OAuth2 -- and in VAmPI's case, whose tokens expire
        after only 60 SECONDS, so a token pasted into .env is often already
        dead by the time a run reaches it. This mode logs in fresh every
        time acquire_token() or refresh_current() is called, including the
        proactive refresh in ensure_fresh() (see AUTH_LOGIN_ASSUMED_TTL_SECONDS
        below): no token in .env is ever reused past its first use.

        This is also what scheme auto-detection (AUTH_MODE=auto) falls back
        to for a BEARER/JWT-declaring spec with no AUTH_STATIC_TOKEN set --
        AUTH_MODE=login_endpoint exists mainly to make that choice explicit
        and self-documenting rather than implicit.

        Env vars:
          AUTH_LOGIN_URL -- the login endpoint.
          AUTH_USERNAME / AUTH_PASSWORD -- credentials to send.
          AUTH_LOGIN_USERNAME_FIELD / AUTH_LOGIN_PASSWORD_FIELD -- JSON
            field names for the request body (default "username"/"password").
          AUTH_LOGIN_TOKEN_FIELD -- dotted path to the token in the JSON
            response (e.g. "data.token" for a nested response). If unset,
            the response's top level is checked for "auth_token", "token",
            "access_token" and "jwt", in that order.
          AUTH_LOGIN_ASSUMED_TTL_SECONDS -- since a plain login response
            rarely states its own expiry, this is how long the token is
            ASSUMED good for (default 45s -- intentionally conservative;
            set it well under the API's real token lifetime, which you may
            need to find out by testing, not under this fuzzer's control).
            Combined with token_refresh_margin_seconds (default 60s, see
            config), a short assumed TTL means ensure_fresh() will log in
            again before essentially every request -- correct and safe for
            a short-lived-token API, and cheap for a small one like VAmPI.

        Returns:
            A fresh BEARER AuthContext.

        Raises:
            AgentError: If the required env vars are missing, the login
                request fails, or the token field isn't found (or isn't a
                string) in the response.
        """
        url = os.environ.get("AUTH_LOGIN_URL", "").strip()
        username = os.environ.get("AUTH_USERNAME", "")
        password = os.environ.get("AUTH_PASSWORD", "")
        if not url or not username or not password:
            raise AgentError(
                "AUTH_LOGIN_URL, AUTH_USERNAME and AUTH_PASSWORD are required for AUTH_MODE=login_endpoint"
            )
        username_field = os.environ.get("AUTH_LOGIN_USERNAME_FIELD", "username")
        password_field = os.environ.get("AUTH_LOGIN_PASSWORD_FIELD", "password")
        token_field = os.environ.get("AUTH_LOGIN_TOKEN_FIELD", "").strip()
        try:
            ttl = float(os.environ.get("AUTH_LOGIN_ASSUMED_TTL_SECONDS", "45"))
        except ValueError as exc:
            raise AgentError("AUTH_LOGIN_ASSUMED_TTL_SECONDS must be a number") from exc

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    url, json={username_field: username, password_field: password}
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            # Never include the response body here: a failed login can echo
            # the submitted credentials back.
            raise AgentError(f"Login endpoint {url} failed: {exc}") from exc

        token = self._extract_login_token(data, token_field)
        return AuthContext(
            scheme=AuthScheme.BEARER,
            token=token,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl),
        )

    @staticmethod
    def _extract_login_token(data: Any, token_field: str) -> str:
        """Pull the token out of a login response.

        Args:
            data: The parsed JSON login response.
            token_field: A dotted path ("data.token") if the caller set
                AUTH_LOGIN_TOKEN_FIELD explicitly; empty to try a short list
                of common top-level field names instead (the un-configured
                default, matching plain APIs that use one of them).

        Returns:
            The token string.

        Raises:
            AgentError: If the configured field path doesn't resolve to a
                string, or (unconfigured case) none of the common field
                names are present.
        """
        if token_field:
            node: Any = data
            for part in token_field.split("."):
                if not isinstance(node, dict) or part not in node:
                    raise AgentError(f"Login response had no field '{token_field}'")
                node = node[part]
            if not isinstance(node, str):
                raise AgentError(f"Login response field '{token_field}' was not a string token")
            return node

        if isinstance(data, dict):
            for candidate in ("auth_token", "token", "access_token", "jwt"):
                value = data.get(candidate)
                if isinstance(value, str):
                    return value
        raise AgentError(
            f"Login response had none of the common token fields (auth_token/token/access_token/jwt): "
            f"{data!r}. Set AUTH_LOGIN_TOKEN_FIELD to the correct field name (dotted path for nested)."
        )

    # -- OAuth2 Authorization Code + PKCE via headless Playwright --------

    async def _acquire_oauth2_pkce(self) -> AuthContext:
        """Perform a full OAuth2 Authorization Code + PKCE flow.

        Drives a headless Playwright browser through AUTH_AUTHORIZE_URL,
        detects and fills any login form encountered (via a CSS heuristic,
        falling back to LLM-assisted selector detection), captures the
        redirect containing the authorization code, then exchanges that
        code for a token at AUTH_TOKEN_URL.

        Returns:
            An AuthContext populated from the final token exchange.

        Raises:
            AgentError: If required environment variables are missing, if
                Playwright cannot complete the browser flow, or if the
                token exchange fails.
        """
        authorize_url = os.environ.get("AUTH_AUTHORIZE_URL")
        token_url = os.environ.get("AUTH_TOKEN_URL")
        client_id = os.environ.get("AUTH_CLIENT_ID")
        redirect_uri = os.environ.get("AUTH_REDIRECT_URI", "http://localhost:8765/callback")
        username = os.environ.get("AUTH_USERNAME")
        password = os.environ.get("AUTH_PASSWORD")
        if not authorize_url or not token_url or not client_id:
            raise AgentError(
                "AUTH_AUTHORIZE_URL, AUTH_TOKEN_URL, AUTH_CLIENT_ID are required for oauth2_pkce"
            )

        code_verifier, code_challenge = generate_pkce_pair()
        state_param = secrets.token_urlsafe(16)
        authorize_params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "state": state_param,
        }
        # Without `scope` the token carries no scopes at all and every
        # user-scoped endpoint answers 403. Space-separated, as per RFC 6749.
        scopes = os.environ.get("AUTH_SCOPES", "").strip()
        if scopes:
            authorize_params["scope"] = scopes
        query = urlencode(authorize_params)
        full_authorize_url = f"{authorize_url}?{query}"

        auth_code = await self._drive_browser_login(full_authorize_url, redirect_uri, username, password)

        payload = await self._post_token_endpoint(
            token_url,
            {
                "grant_type": "authorization_code",
                "code": auth_code,
                "redirect_uri": redirect_uri,
                "client_id": client_id,
                "code_verifier": code_verifier,
            },
        )
        return self._auth_context_from_token_payload(AuthScheme.OAUTH2_AUTH_CODE_PKCE, payload)

    async def _drive_browser_login(
        self,
        authorize_url: str,
        redirect_uri: str,
        username: Optional[str],
        password: Optional[str],
    ) -> str:
        """Use headless Playwright to complete a browser-based login and
        capture the resulting authorization code.

        Args:
            authorize_url: The fully-built authorization URL (including
                PKCE challenge and state).
            redirect_uri: The redirect URI the flow will eventually hit,
                which carries "?code=..." once login succeeds.
            username: Username to fill in, if a login form is encountered.
            password: Password to fill in, if a login form is encountered.

        Returns:
            The extracted "code" query parameter from the redirect URL.

        Raises:
            AgentError: If Playwright cannot reach the redirect within its
                timeout, or if no login form fields can be located.
        """
        # Imported lazily: Playwright pulls in a browser binary dependency
        # that is only needed on this exact code path.
        from playwright.async_api import async_playwright

        redirect_host = urlparse(redirect_uri).netloc

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            page = await browser.new_page()
            try:
                await page.goto(authorize_url, wait_until="domcontentloaded")

                if redirect_host and redirect_host in page.url:
                    return self._extract_code_from_url(page.url)

                if username and password:
                    await self._fill_login_form(page, username, password)

                await page.wait_for_url(f"**{redirect_host}**", timeout=30_000)
                return self._extract_code_from_url(page.url)
            finally:
                await browser.close()

    async def _fill_login_form(self, page: Any, username: str, password: str) -> None:
        """Locate and fill a username/password login form on the current page.

        Tries a fast CSS heuristic first; falls back to asking the LLM to
        identify selectors from the page HTML when the heuristic finds
        nothing.

        Args:
            page: The active Playwright Page.
            username: Username value to fill.
            password: Password value to fill.

        Raises:
            AgentError: If no usable form fields can be located by either
                method.
        """
        password_selector = "input[type='password']"
        username_selector = "input[type='email'], input[type='text'], input[name*='user' i]"
        submit_selector = "button[type='submit'], input[type='submit']"

        if await page.locator(password_selector).count() > 0:
            await page.locator(username_selector).first.fill(username)
            await page.locator(password_selector).first.fill(password)
            await page.locator(submit_selector).first.click()
            return

        html_preview = (await page.content())[:4000]
        api_key = (getattr(self.settings, "llm", {}) or {}).get("api_key", "") if self.settings else ""
        llm_model = (getattr(self.settings, "llm", {}) or {}).get("models", {}).get("light", "llama-3.1-8b-instant") if self.settings else "llama-3.1-8b-instant"

        client = GroqClient(api_key=api_key)
        try:
            raw = await client.generate(
                model=llm_model,
                prompt=render(DOM_NAVIGATION_PROMPT, html_preview=html_preview),
                temperature=0.0,
                max_tokens=150,
            )
            selectors = extract_json(raw)
        except Exception as exc:  # noqa: BLE001 - LLM output can fail to parse
            raise AgentError(f"Could not locate login form fields: {exc}") from exc
        finally:
            await client.close()

        await page.locator(selectors["username_selector"]).first.fill(username)
        await page.locator(selectors["password_selector"]).first.fill(password)
        await page.locator(selectors["submit_selector"]).first.click()

    def _extract_code_from_url(self, url: str) -> str:
        """Pull the "code" query parameter out of a redirect URL.

        Args:
            url: The full redirect URL.

        Returns:
            The authorization code.

        Raises:
            AgentError: If no "code" parameter is present.
        """
        params = parse_qs(urlparse(url).query)
        codes = params.get("code")
        if not codes:
            raise AgentError(f"Redirect URL contained no authorization code: {url}")
        return codes[0]