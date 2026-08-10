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

        scheme = _detect_scheme_from_ir(state.ir.security_schemes)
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
        state.auth_context = auth_context
        return state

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
            return await self._acquire_bearer_via_login()
        if scheme is AuthScheme.OAUTH2_CLIENT_CREDENTIALS:
            return await self._acquire_oauth2_client_credentials()
        if scheme is AuthScheme.OAUTH2_PASSWORD:
            return await self._acquire_oauth2_password()
        if scheme is AuthScheme.OAUTH2_AUTH_CODE_PKCE:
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
    async def _post_token_endpoint(self, token_url: str, data: dict[str, str]) -> dict[str, Any]:
        """POST to an OAuth2-style token endpoint and return the JSON body.

        Args:
            token_url: The token endpoint URL.
            data: Form-encoded POST body.

        Returns:
            The parsed JSON response.

        Raises:
            AgentError: If the endpoint returns a non-2xx response or an
                unparsable body, after retries are exhausted.
        """
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(token_url, data=data)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as exc:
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
            {
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
            },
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

    async def _acquire_bearer_via_login(self) -> AuthContext:
        """Acquire a bearer token by POSTing credentials to a login endpoint.

        Many APIs that declare `type: http, scheme: bearer` do not use a
        formal OAuth2 grant at all -- they expose a plain
        POST /login {username, password} -> {token} endpoint. This method
        covers that common case using AUTH_LOGIN_URL.

        Returns:
            An AuthContext with the returned token as a bearer token.

        Raises:
            AgentError: If required environment variables are missing or
                the login endpoint does not return a recognizable token
                field.
        """
        login_url = os.environ.get("AUTH_LOGIN_URL")
        username = os.environ.get("AUTH_USERNAME")
        password = os.environ.get("AUTH_PASSWORD")
        if not login_url or not username or not password:
            raise AgentError("AUTH_LOGIN_URL, AUTH_USERNAME, AUTH_PASSWORD are required for bearer auth")

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    login_url, json={"username": username, "password": password}
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPError as exc:
            raise AgentError(f"Login endpoint {login_url} failed: {exc}") from exc

        token = payload.get("token") or payload.get("access_token") or payload.get("jwt")
        if not token:
            raise AgentError(f"Login response contained no recognizable token field: {payload!r}")
        return AuthContext(scheme=AuthScheme.BEARER, token=token)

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
        query = urlencode(
            {
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
                "state": state_param,
            }
        )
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