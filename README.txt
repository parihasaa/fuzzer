============================================================
README -- Dependency-Guided REST API Fuzzer
============================================================

WHAT THIS IS
------------------------------------------------------------
A REST API security fuzzer that:
  1. Builds a dependency graph from an OpenAPI/Swagger specification
     (which operations produce data other operations need).
  2. Confirms that graph against the live target by actually
     propagating real values between requests.
  3. Verifies specific vulnerability classes (BOLA, SQL injection,
     NoSQL injection, mass assignment, JWT weaknesses, missing
     authentication, missing rate limiting) through live,
     reproducible comparisons rather than single-response guesses.

See report.pdf / report.tex for the full methodology and results.
See TOOLS_AND_SOFTWARE.txt for everything you need installed first.
See SETUP_GUIDE.md for step-by-step instructions for each target.
This file covers configuration and day-to-day setup only.


PROJECT LAYOUT
------------------------------------------------------------
  config\
    default.yaml            base configuration, inherited by all others
    vampi.yaml              ready-made config for VAmPI
    spotify_public.yaml     Spotify, public catalog, app-only token
    spotify_public_full.yaml  Spotify, unrestricted (for re-checking
                               which endpoints are actually allowed)
    spotify_user.yaml       Spotify, user-scoped endpoints
  src\fuzzer\                the fuzzer's own source code
  scripts\
    spotify_check.py          diagnostic: tests your Spotify
                               credentials before a real run
    spotify_get_refresh_token.py   one-time login helper for Spotify
                               user-scoped testing
  tests\test_patches.py      the project's own automated test suite
  data\specs\                 put downloaded OpenAPI spec files here
  data\runs\<timestamp>\      every run's own report.html, SARIF file,
                               and metrics.json land here automatically
  .env                        your credentials (NEVER commit this file)
  .env.example                a template showing every setting .env
                               can contain, with explanations


ONE-TIME INSTALLATION
------------------------------------------------------------
From the project root, in Command Prompt or PowerShell:

    python -m venv venv
    venv\Scripts\activate
    pip install -e .

Your prompt should now start with "(venv)". Confirm it worked:

    python -c "import fuzzer; print('ok')"

If that fails with "No module named 'fuzzer'", you are either not
inside the venv, or the editable install did not complete --
re-run `pip install -e .` from the project root (the folder
containing config\ and src\).


CONFIGURING .env
------------------------------------------------------------
Copy the template once:

    copy .env.example .env

Then edit .env in a text editor and fill in ONLY the section for the
target you are about to run. Leave every other section's values
blank or commented out -- an unrelated leftover value (especially
AUTH_STATIC_TOKEN) can silently override the mode you actually meant
to use. The four supported authentication modes are:

  AUTH_MODE=client_credentials   -- Spotify-style app-only OAuth2
  AUTH_MODE=refresh_token        -- Spotify-style user OAuth2
  AUTH_MODE=static_token         -- a token you already have, fixed
                                     for the whole run (only safe for
                                     long-lived tokens)
  AUTH_MODE=login_endpoint       -- logs in fresh with a username and
                                     password every time a token is
                                     needed (use this for VAmPI, whose
                                     tokens expire after 60 seconds)

A second, independent identity (AUTH2_*) is optional and only needed
for BOLA testing -- see SETUP_GUIDE.md for how to create one for each
target.

Optional backends (leave blank to skip entirely; the fuzzer logs a
warning and continues without them):
  NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD
  QDRANT_URL / QDRANT_API_KEY
  GROQ_API_KEY / GROQ_MODEL_MAIN / GROQ_MODEL_LIGHT


CHOOSING / EDITING A CONFIG FILE
------------------------------------------------------------
Each config\*.yaml file controls what the fuzzer does once it's
authenticated: which methods and paths to skip, how many requests to
spend, and which optional verification passes to turn on. The ones
provided are ready to use as-is. The settings you are most likely to
want to adjust yourself:

  max_probing_requests          overall request budget for the run
  exclude_methods                e.g. [PUT, POST, DELETE] to stay
                                  read-only
  exclude_path_substrings        e.g. ["/password"] to protect a
                                  shared account's state
  max_bola_requests               0 disables BOLA testing entirely
                                  (e.g. when no second identity is set up)
  attempt_rate_limit_verification  off by default -- turn on only when
                                  you want to deliberately burst-test
                                  a login/OTP/reset endpoint
  max_mass_assignment_ops, max_unauthenticated_access_ops,
  max_jwt_requests, max_nosql_probe_ops
                                  caps on the newer verification passes;
                                  set to 0 to disable any one of them

Every setting not mentioned above is documented with an inline
comment directly in config\default.yaml.


RUNNING THE FUZZER
------------------------------------------------------------
General form, from the project root with the venv active:

    python -m fuzzer.main run --spec <path-or-URL-to-spec> --config config\<name>.yaml

Example (VAmPI, once it's running and .env is configured -- see
SETUP_GUIDE.md for the full walkthrough including user creation):

    python -m fuzzer.main run --spec data\specs\vampi-openapi3.yml --config config\vampi.yaml

The console prints a live log followed by a summary table. The full
report (an interactive HTML dependency-graph page, a SARIF file for
import into other tools, and a metrics.json) is written to
data\runs\<timestamp>\ -- open report.html in a browser to see the
dependency graph and findings table.


VERIFYING THE INSTALLATION / AFTER APPLYING A CODE PATCH
------------------------------------------------------------
    python -m pytest tests\test_patches.py -q

This should report every test passing with no failures. Run this
after copying in any updated files to confirm nothing broke.


TROUBLESHOOTING QUICK REFERENCE
------------------------------------------------------------
"No module named 'fuzzer'"
    The venv isn't active, or `pip install -e .` wasn't run from the
    project root. Check your prompt starts with "(venv)".

Every request gets a 401
    Check .env: is AUTH_MODE actually set to what you intended? A
    leftover AUTH_STATIC_TOKEN line is the most common cause of this
    even when AUTH_MODE looks correct -- delete it, don't just leave
    it commented near the lines you're actually using.

"authentication keeps failing (5 consecutive 401 responses)" and the
run stops early
    This is the fuzzer protecting itself from wasting its whole
    budget on a broken credential -- it is not a bug. Fix the
    credential in .env and run again.

Run reports many findings, all the same type, on ordinary successful
requests
    Open the SARIF file's message.text for one of them before
    treating it as a real vulnerability -- schema_violation findings
    in particular can reflect the OpenAPI spec itself being slightly
    inaccurate rather than the target API being wrong. The fuzzer
    already downgrades the ambiguous case (missing_required_field) to
    LOW severity / STRONG_CANDIDATE for exactly this reason.

See SETUP_GUIDE.md for target-specific troubleshooting (VAmPI's short
token lifetime, crAPI's email-verification steps, Spotify's
Development Mode access restrictions).
