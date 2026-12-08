"""Quick diagnostic: what does Spotify actually answer for your app?

Run this BEFORE the fuzzer when every probe fails. It makes three harmless GET
calls and prints the raw status and message, so you can tell apart:
  * 403 "premium subscription required"  -> the app OWNER account needs Premium
  * 403 "Forbidden" on every call         -> Development Mode access rules
  * 401                                   -> wrong/expired credentials
  * 200                                   -> the API works; the problem is elsewhere

Reads AUTH_CLIENT_ID / AUTH_CLIENT_SECRET (and AUTH_REFRESH_TOKEN if present)
from .env. Never prints tokens or secrets.

Usage:  python scripts/spotify_check.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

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

API_BASE = os.environ.get("SPOTIFY_API_BASE", "https://api.spotify.com/v1")
TOKEN_URL = os.environ.get("AUTH_TOKEN_URL", "https://accounts.spotify.com/api/token")

# Public catalog ids from Spotify's own documentation examples.
CALLS = [
    ("GET /albums/{id}", "/albums/4aawyAB9vmqN3uQ7FjRGTy"),
    ("GET /tracks/{id}", "/tracks/11dFghVXANMlKmJXsNCbNl"),
    ("GET /search", "/search?q=radiohead&type=artist&limit=5"),
]


def _request(url: str, headers: dict[str, str], data: bytes | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Network error talking to {url}: {exc.reason}")


def _token(form: dict[str, str], client_id: str, client_secret: str | None) -> str:
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    if client_secret:
        headers["Authorization"] = "Basic " + base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    else:
        form = {**form, "client_id": client_id}
    status, body = _request(TOKEN_URL, headers, urllib.parse.urlencode(form).encode())
    if status != 200:
        raise SystemExit(f"Token request failed: HTTP {status} {body[:300]}")
    return json.loads(body)["access_token"]


def _message(body: str) -> str:
    try:
        parsed = json.loads(body)
        err = parsed.get("error")
        if isinstance(err, dict):
            return str(err.get("message", ""))
        return str(err or parsed)[:200]
    except ValueError:
        return body[:200]


def run_calls(label: str, token: str, extra: list[tuple[str, str]] | None = None) -> list[int]:
    print(f"\n== {label}")
    codes = []
    for name, path in CALLS + (extra or []):
        status, body = _request(API_BASE + path, {"Authorization": f"Bearer {token}"})
        codes.append(status)
        note = "" if status == 200 else f"  -> {_message(body)}"
        print(f"  {name:<20} HTTP {status}{note}")
    return codes


def main() -> None:
    client_id = os.environ.get("AUTH_CLIENT_ID", "").strip()
    client_secret = os.environ.get("AUTH_CLIENT_SECRET", "").strip() or None
    print(f"Using .env: {ENV_PATH or 'none found (reading the process environment only)'}")
    if not client_id or not client_secret:
        missing = [n for n, v in (("AUTH_CLIENT_ID", client_id), ("AUTH_CLIENT_SECRET", client_secret)) if not v]
        raise SystemExit(f"Missing or empty in .env: {', '.join(missing)}")

    results = {"client credentials (app-only token)": run_calls(
        "client credentials (app-only token)", _token({"grant_type": "client_credentials"}, client_id, client_secret)
    )}

    refresh = os.environ.get("AUTH_REFRESH_TOKEN", "").strip()
    if refresh:
        token = _token({"grant_type": "refresh_token", "refresh_token": refresh}, client_id, client_secret)
        results["user token (refresh token)"] = run_calls(
            "user token (refresh token)", token, [("GET /me", "/me")]
        )
    else:
        print("\n(No AUTH_REFRESH_TOKEN set: skipping the user-token check.)")

    print()
    for name, codes in results.items():
        if all(code == 200 for code in codes):
            print(f"{name}: all OK")
        elif all(code == 403 for code in codes):
            print(f"{name}: every call is 403. Since Feb 2026 Development Mode apps need the app OWNER's account to "
                  "have Spotify Premium; also check the app's quota/user settings in the dashboard.")
        elif any(code == 401 for code in codes):
            print(f"{name}: 401 -> credentials rejected or expired.")
        else:
            print(f"{name}: mixed results {codes}; see messages above.")


if __name__ == "__main__":
    sys.exit(main())
