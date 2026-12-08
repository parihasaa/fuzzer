"""One-off helper: log in to Spotify in your own browser and print a refresh token.

Why: the fuzzer's headless-browser login cannot get through Spotify's login
page (captcha / 2FA / social login). Do the login once by hand, put the
printed refresh token in .env as AUTH_REFRESH_TOKEN, and run the fuzzer with
AUTH_MODE=refresh_token -- it then refreshes access tokens by itself and never
needs a browser.

Uses the Authorization Code flow with PKCE, so only the client ID is needed.

Before running:
  1. In the Spotify developer dashboard, open your app -> Settings and add
     this exact Redirect URI:  http://127.0.0.1:8765/callback
     (Spotify no longer accepts "localhost"; use the loopback IP literal.)
  2. Put AUTH_CLIENT_ID in .env (or export it).
  3. Log in to the *throwaway* Spotify account in your browser when prompted.

Usage:   python scripts/spotify_get_refresh_token.py
Options: AUTH_SCOPES (space-separated) overrides the default scope list.
         AUTH_REDIRECT_URI overrides the redirect URI.

Standard library only (python-dotenv is used if installed).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

def _load_env() -> str | None:
    """Load KEY=VALUE pairs from the nearest .env (stdlib only, no python-dotenv).

    Looks in this script's folder, then the project root (its parent), then
    the current directory. Values already set in the environment win.

    Returns:
        The path of the .env file that was loaded, or None if none was found.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.path.dirname(here), os.getcwd()):
        path = os.path.join(folder, ".env")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8-sig") as handle:  # utf-8-sig tolerates a BOM
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip().removeprefix("export ").strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                elif " #" in value:
                    value = value.split(" #", 1)[0].rstrip()
                os.environ.setdefault(key, value)
        return path
    return None


ENV_PATH = _load_env()

AUTHORIZE_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"

# Every scope declared in the sonallux/spotify-web-api spec.
DEFAULT_SCOPES = (
    "app-remote-control playlist-read-private playlist-read-collaborative "
    "playlist-modify-public playlist-modify-private user-library-read "
    "user-library-modify user-read-private user-read-email user-follow-read "
    "user-follow-modify user-top-read user-read-playback-position "
    "user-read-playback-state user-read-recently-played user-read-currently-playing "
    "user-modify-playback-state ugc-image-upload streaming"
)


def build_authorize_url(client_id: str, redirect_uri: str, scopes: str, challenge: str, state: str) -> str:
    """Build the Spotify authorize URL for a PKCE login."""
    query = urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": scopes,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
            "state": state,
        }
    )
    return f"{AUTHORIZE_URL}?{query}"


def wait_for_code(redirect_uri: str, expected_state: str, timeout: float = 300.0) -> str:
    """Run a one-shot local server and return the authorization code."""
    parsed = urllib.parse.urlparse(redirect_uri)
    result: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if urllib.parse.urlparse(self.path).path != parsed.path:
                self.send_response(404)
                self.end_headers()
                return
            if "error" in params:
                result["error"] = params["error"][0]
            elif params.get("state", [""])[0] != expected_state:
                result["error"] = "state_mismatch"
            elif "code" in params:
                result["code"] = params["code"][0]
            message = "Done - you can close this tab." if "code" in result else f"Failed: {result.get('error')}"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(message.encode())

        def log_message(self, *args: object) -> None:  # keep the console clean
            return

    server = HTTPServer((parsed.hostname or "127.0.0.1", parsed.port or 8765), Handler)
    server.timeout = 1.0
    stop_at = threading.Event()
    timer = threading.Timer(timeout, stop_at.set)
    timer.start()
    try:
        while not result and not stop_at.is_set():
            server.handle_request()
    finally:
        timer.cancel()
        server.server_close()
    if "code" not in result:
        raise SystemExit(f"Login failed or timed out: {result.get('error', 'timeout')}")
    return result["code"]


def exchange_code(client_id: str, redirect_uri: str, code: str, verifier: str) -> dict:
    """Exchange the authorization code for tokens (PKCE: no client secret)."""
    body = urllib.parse.urlencode(
        {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "code_verifier": verifier,
        }
    ).encode()
    request = urllib.request.Request(TOKEN_URL, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Token exchange failed: HTTP {exc.code} {exc.read().decode(errors='replace')}")


def main() -> None:
    client_id = os.environ.get("AUTH_CLIENT_ID", "").strip()
    print(f"Using .env: {ENV_PATH or 'none found (reading the process environment only)'}")
    if not client_id:
        raise SystemExit("AUTH_CLIENT_ID is missing or empty in .env.")
    redirect_uri = os.environ.get("AUTH_REDIRECT_URI", "http://127.0.0.1:8765/callback")
    scopes = os.environ.get("AUTH_SCOPES", "").strip() or DEFAULT_SCOPES

    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)

    url = build_authorize_url(client_id, redirect_uri, scopes, challenge, state)
    print("Opening your browser. Log in with the THROWAWAY Spotify account and approve access.")
    print(f"If it does not open, visit:\n{url}\n")
    webbrowser.open(url)

    code = wait_for_code(redirect_uri, state)
    tokens = exchange_code(client_id, redirect_uri, code, verifier)
    refresh_token = tokens.get("refresh_token")
    if not refresh_token:
        raise SystemExit("Spotify returned no refresh_token; re-run and make sure you approved the request.")

    print("Success. Add this to your .env (keep it secret):\n")
    print(f"AUTH_MODE=refresh_token\nAUTH_REFRESH_TOKEN={refresh_token}\n")
    print(f"Scopes granted: {tokens.get('scope', '(not reported)')}")


if __name__ == "__main__":
    sys.exit(main())
