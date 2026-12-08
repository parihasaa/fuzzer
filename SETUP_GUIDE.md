# Setup Guide: Running the Fuzzer Against VAmPI, crAPI, and Spotify

This guide assumes Windows with Command Prompt or PowerShell, and that you
have already installed the tools listed in `TOOLS_AND_SOFTWARE.txt`. Every
command below is one you can copy and paste as-is; replace only the values
written in `<angle brackets>`.

---

## 0. Install the fuzzer itself

```
cd C:\path\to\fuzzer
python -m venv venv
venv\Scripts\activate
pip install -e .
copy .env.example .env
```

Confirm it installed correctly:

```
python -c "import fuzzer; print('ok')"
python -m pytest tests\test_patches.py -q
```

Both commands should succeed with no errors before continuing.

---

## 1. VAmPI (small, intentionally vulnerable API)

### 1.1 Start VAmPI

Easiest option, with Docker Desktop running:

```
docker run -d -p 5000:5000 --name vampi erev0s/vampi
```

Confirm it's up:

```
curl http://localhost:5000/
```

### 1.2 Seed the database

VAmPI needs its sample data created once before you fuzz it:

```
curl http://localhost:5000/createdb
```

(`vampi.yaml` already excludes this endpoint from the fuzzer's own
probing, so a run will never reset your data mid-way.)

### 1.3 Download VAmPI's OpenAPI spec

```
mkdir data\specs
curl -o data\specs\vampi-openapi3.yml https://raw.githubusercontent.com/erev0s/VAmPI/master/openapi_specs/openapi3.yml
```

### 1.4 Create two users (one primary, one for BOLA testing)

VAmPI's tokens expire after only 60 seconds, so the fuzzer logs in fresh
each time rather than using a fixed token -- you only need to register
the accounts once, here:

```powershell
$u1 = @{ username="fuzzerA1"; password="Fuzz!Test123"; email="a1@example.com" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:5000/users/v1/register -ContentType application/json -Body $u1

$u2 = @{ username="fuzzerA2"; password="Fuzz!Test123"; email="a2@example.com" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:5000/users/v1/register -ContentType application/json -Body $u2
```

Each should respond `{"status":"success", ...}`. If a username is
already taken, pick a different one and re-run that line.

**Important:** the fuzzer will genuinely test `update_password` and
`update_email` on these accounts, which changes their real credentials.
If you re-run the fuzzer later and login starts failing, register two
*new* usernames rather than reusing ones from an earlier run.

### 1.5 Configure `.env`

Open `.env` and set:

```
AUTH_MODE=login_endpoint
AUTH_LOGIN_URL=http://localhost:5000/users/v1/login
AUTH_USERNAME=fuzzerA1
AUTH_PASSWORD=Fuzz!Test123

AUTH2_MODE=login_endpoint
AUTH2_USERNAME=fuzzerA2
AUTH2_PASSWORD=Fuzz!Test123
```

Delete (not just comment out) any `AUTH_STATIC_TOKEN` line left over
from an earlier setup -- its presence can silently override
`AUTH_MODE` in some configurations.

### 1.6 Run the fuzzer

```
python -m fuzzer.main run --spec data\specs\vampi-openapi3.yml --config config\vampi.yaml
```

### 1.7 Read the results

The console prints a summary table; the full report is written to
`data\runs\<timestamp>\`. Open `report.html` in a browser for the
dependency graph, or `report.sarif` for the detailed, tool-readable
findings list.

### Troubleshooting

- **Every call 401s immediately** -- almost always a leftover
  `AUTH_STATIC_TOKEN` in `.env`, or a typo in `AUTH_USERNAME`/
  `AUTH_PASSWORD`. Test the login directly:
  `Invoke-RestMethod -Uri http://localhost:5000/users/v1/login -Method Post -ContentType application/json -Body (@{username="fuzzerA1";password="Fuzz!Test123"} | ConvertTo-Json)`
- **Login fails with "Password is not correct"** -- the account's
  password was changed by an earlier fuzzer run (see 1.4's warning).
  Register a fresh username.

---

## 2. crAPI (larger, intentionally vulnerable API)

### 2.1 Check available RAM first

```
systeminfo | findstr /C:"Total Physical Memory" /C:"Available Physical Memory"
```

crAPI starts about ten containers (two API services, a chatbot, a web
front end, Postgres, MongoDB, a vector store, MailHog, and a gateway).
Close other applications if you're below ~4 GB free.

### 2.2 Download and start crAPI

Run this from a folder outside OneDrive (OneDrive's sync can interfere
with Docker volume mounts):

```
curl.exe -o crapi.zip https://github.com/OWASP/crAPI/archive/refs/heads/main.zip
tar -xf crapi.zip
cd crAPI-main\deploy\docker
docker compose pull
docker compose -f docker-compose.yml --compatibility up -d
```

The first pull takes a while. Once it's finished, confirm both of
these load in a browser:

- `http://localhost:8888` -- the crAPI web app
- `http://localhost:8025` -- MailHog, where crAPI's own emails land

### 2.3 Create a user (and a second one for BOLA testing)

```powershell
$u1 = @{ email="fuzz1@example.com"; name="Fuzz One"; number="9876543210"; password="Fuzz!Test123" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8888/identity/api/auth/signup -ContentType application/json -Body $u1
$l1 = @{ email="fuzz1@example.com"; password="Fuzz!Test123" } | ConvertTo-Json
$t1 = (Invoke-RestMethod -Method Post -Uri http://localhost:8888/identity/api/auth/login -ContentType application/json -Body $l1).token

$u2 = @{ email="fuzz2@example.com"; name="Fuzz Two"; number="9876543211"; password="Fuzz!Test123" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8888/identity/api/auth/signup -ContentType application/json -Body $u2
$l2 = @{ email="fuzz2@example.com"; password="Fuzz!Test123" } | ConvertTo-Json
$t2 = (Invoke-RestMethod -Method Post -Uri http://localhost:8888/identity/api/auth/login -ContentType application/json -Body $l2).token

$t1; $t2
```

Copy the two printed tokens -- crAPI's tokens are long-lived (about a
week), so a fixed-token mode is fine here, unlike VAmPI.

### 2.4 Download the spec and configure `.env`

```
curl -o data\specs\crapi-openapi-spec.json https://raw.githubusercontent.com/OWASP/crAPI/main/openapi-spec/crapi-openapi-spec.json
```

In `.env`:

```
AUTH_MODE=static_token
AUTH_STATIC_TOKEN=<paste t1 here>

AUTH2_MODE=static_token
AUTH2_STATIC_TOKEN=<paste t2 here>
```

### 2.5 Run the fuzzer

```
python -m fuzzer.main run --spec data\specs\crapi-openapi-spec.json --config config\crapi.yaml
```

(If `config\crapi.yaml` doesn't exist in your copy of the project yet,
copy `config\default.yaml` to `config\crapi.yaml` first and, at
minimum, add `exclude_path_substrings: ["/auth/", "reset-password",
"verify-email-token"]` under `dependency_discovery` -- those endpoints
send real emails or can lock the account you're using out.)

### 2.6 Reset crAPI between runs (optional)

Fuzzing creates real posts, orders, and coupons. To start clean:

```
docker compose -f docker-compose.yml --compatibility down -v
docker compose -f docker-compose.yml --compatibility up -d
```

(then repeat 2.3 to create fresh users -- the database is wiped by
`-v`.)

### Troubleshooting

- **Containers won't start / Docker runs out of memory** -- increase
  Docker Desktop's memory limit in Settings > Resources, or close
  other applications.
- **A vehicle/mechanic-report endpoint always 404s** -- some crAPI
  flows (adding a vehicle) need a VIN and PIN delivered by email;
  check MailHog (`http://localhost:8025`) for that message if you
  want to exercise those endpoints by hand before fuzzing them.

---

## 3. Spotify Web API (optional, real-world target)

### 3.1 Prerequisites

You need a Spotify account with an **active Premium subscription**
for whichever account owns the developer app -- this is a Spotify
platform requirement for Development Mode apps, not something this
project can change. Confirm you have Premium before continuing.

### 3.2 Register a developer app

1. Go to `https://developer.spotify.com/dashboard` and log in.
2. Create an app. For "Which API/SDKs are you planning to use?"
   select only **Web API**.
3. Add `http://127.0.0.1:8765/callback` as a Redirect URI (needed
   later for user-scoped testing).
4. Open the app's Settings and copy the **Client ID** and **Client
   secret**.

### 3.3 Configure `.env` for the public catalog

```
AUTH_MODE=client_credentials
AUTH_TOKEN_URL=https://accounts.spotify.com/api/token
AUTH_CLIENT_ID=<your client id>
AUTH_CLIENT_SECRET=<your client secret>
```

### 3.4 Check access before running a full fuzz

```
python scripts\spotify_check.py
```

If every call returns `403 Active premium subscription required`,
Premium isn't active on the app-owner's account yet -- fix that
before continuing. If it returns `200 OK`, you're clear.

### 3.5 Run the fuzzer (public catalog)

```
python -m fuzzer.main run --spec https://raw.githubusercontent.com/sonallux/spotify-web-api/main/fixed-spotify-open-api.yml --config config\spotify_public.yaml
```

`config\spotify_public.yaml` is scoped to the endpoints independently
confirmed reachable under Spotify's Development Mode policy. Use
`config\spotify_public_full.yaml` instead only if you want to
re-verify that boundary yourself (expect many 403s -- that's Spotify's
own access control working correctly, not a bug).

### 3.6 User-scoped endpoints (optional)

1. Run the one-time login helper:
   ```
   python scripts\spotify_get_refresh_token.py
   ```
   This opens your browser -- log in with the Spotify account you
   want to test as, and approve access.
2. Copy the printed lines into `.env`:
   ```
   AUTH_MODE=refresh_token
   AUTH_REFRESH_TOKEN=<printed value>
   ```
3. Run:
   ```
   python -m fuzzer.main run --spec https://raw.githubusercontent.com/sonallux/spotify-web-api/main/fixed-spotify-open-api.yml --config config\spotify_user.yaml
   ```

### Troubleshooting

- **401 on every request in a `refresh_token` run, even the first
  call** -- the refresh token itself is likely invalid, expired, or
  was issued to a different Client ID than is currently in `.env`.
  Re-run `scripts\spotify_get_refresh_token.py` to get a fresh one.
- **A previously-working endpoint now 403s** -- Spotify's Development
  Mode allowlist can change without notice. Re-run
  `config\spotify_public_full.yaml` to re-establish which endpoints
  are currently reachable.

---

## 4. Reading Results (any target)

Every run writes three files to `data\runs\<timestamp>\`:

| File | Use it for |
|---|---|
| `report.html` | The interactive dependency graph, plus a findings table. Open in any browser. |
| `report.sarif` | The same findings in SARIF format, for import into other security tools or CI pipelines. |
| `metrics.json` | Raw numbers (requests sent, coverage percentages, edge counts) for your own analysis or reporting. |

See `report.pdf` (Section 6.1, "Metrics: Precise Definitions") for what
each percentage in `metrics.json` actually means before quoting it in
your own write-up.
