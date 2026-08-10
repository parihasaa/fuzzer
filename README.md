# API Dependency Fuzzer

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Llama_3.1-F55036?style=for-the-badge)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph-orange?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active_Development-brightgreen?style=for-the-badge)

**A Multi-Agent Reinforcement Learning framework for automated REST API dependency discovery.**

Given any REST API with an OpenAPI/Swagger spec, this framework automatically discovers, confirms, and visualises the hidden dependency chains between API endpoints — the relationships that no static analysis tool can find.

[Features](#features) · [How It Works](#how-it-works) · [Quick Start](#quick-start) · [Results](#results) · [Architecture](#architecture) · [Comparison](#comparison-with-existing-tools)

</div>

---

## What Is an API Dependency?

When working with REST APIs, most calls form chains — the output of one call becomes the input of the next:

```
POST /employees          →  returns { employeeId: 4 }
GET  /employees/4        →  needs employeeId=4 in path
POST /assignments        →  needs employeeId=4 in body
DELETE /assignments/4/7/ →  needs employeeId, projectId, commitDate
```

The relationship **"you must call A before B because B needs a value only A produces"** is called an API dependency. Unlike database foreign keys, these are **implicit and undocumented** — they must be discovered by observation.

This framework finds them automatically.

---

## Features

- **Universal** — works on any REST API with an OpenAPI 2.0 or 3.x spec
- **Three-tier confidence graph** — static (spec-based), runtime-confirmed, and runtime-discovered dependencies
- **MARL architecture** — two cooperating RL agents: one selects endpoints, one generates valid request bodies
- **LLM value generation** — uses Groq/Llama-3.1 to generate semantically valid POST/PUT bodies (100% parse rate achieved)
- **Smart clustering** — KMeans groups endpoints by behaviour, guides RL exploration order
- **Rich graph output** — PNG visualisation + GEXF (Gephi) + JSON edge list
- **Completely free** — uses Groq free tier, no OpenAI costs
- **97% coverage** achieved on the PTS benchmark API in 30 episodes

---

## How It Works

The framework runs a 6-stage pipeline:

```
OpenAPI Spec
     │
     ▼
┌─────────────────────────────────────────────────┐
│  Stage 1: Parse Spec                            │
│  Extract endpoints, params, response fields     │
└──────────────────────────┬──────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────┐
│  Stage 2: ML Dependency Detection               │
│  TF-IDF similarity → static dependency graph   │
│  Grey edges in output graph                     │
└──────────────────────────┬──────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────┐
│  Stage 3: API Clustering                        │
│  KMeans / tag-based → resource clusters         │
│  Guides RL exploration order                    │
└──────────────────────────┬──────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────┐
│  Stage 4: RL Operation Agent                    │
│  Epsilon-greedy Q-learning                      │
│  Selects which endpoint to call next            │
└──────────────────────────┬──────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────┐
│  Stage 5: LLM Value Agent (Groq/Llama)          │
│  Generates valid POST/PUT request bodies        │
│  3 strategies: realistic / minimal / boundary  │
└──────────────────────────┬──────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────┐
│  Stage 6: Executor + Graph Update               │
│  Real HTTP calls → extract values               │
│  Confirm static edges (grey→blue)               │
│  Discover new edges not in spec (green)         │
└──────────────────────────┬──────────────────────┘
                           │
                           ▼
            Dependency Graph Output
         (PNG + GEXF + JSON edge list)
```

### Output Graph — Three Edge Types

| Edge | Colour | Meaning |
|------|--------|---------|
| OAS Static | Dim grey | TF-IDF found similar field names — hypothesis |
| Runtime Confirmed | Blue arrow | Execution proved the dependency exists |
| Runtime Discovered | **Green thick arrow** | Found at runtime — not in the spec at all |

The **green edges are the most valuable** — dependencies the developer never documented, found purely by observing real value flow between API calls.

---

## Quick Start

### Prerequisites

```bash
pip install requests networkx scikit-learn numpy matplotlib groq
```

Get a **free** Groq API key at [console.groq.com](https://console.groq.com) — no credit card needed.

### Run on Any API

```bash
python api_fuzzer_universal.py
```

The script prompts you interactively:

```
Spec source   : http://localhost:8080/v3/api-docs
                  OR path/to/spec.json
Base URL      : http://localhost:8080
API name      : my_api
Username      : admin          (leave blank if no auth)
Password      : admin123       (leave blank if no auth)
Episodes      : 20
Steps/episode : 20
```

Output is saved to `results/{api_name}/`:
- `dependency_graph.png` — visual graph
- `graph_edges.json` — machine-readable edge list
- `graph.gexf` — import into Gephi for interactive exploration
- `call_log.json` — full HTTP call history
- `value_store.json` — all values extracted from responses

### Run on Project Tracking System (PTS)

```bash
# 1. Start PTS server
cd project-tracking-system-backend-app
mvn spring-boot:run

# 2. Reset admin password via H2 console
# Open: http://localhost:8080/app/h2-console
# JDBC URL: jdbc:h2:mem:pfa_dev_db  User: sa  Password: (empty)
# Run: UPDATE user_credentials SET password='<bcrypt_hash>' WHERE username='admin';

# 3. Run the fuzzer
cd api-fuzzer
python main.py

# 4. Open the graph
start state\dependency_graph_v2.png   # Windows
open state/dependency_graph_v2.png    # Mac
```

---

## Project Structure

```
api-fuzzer/
├── main.py                        # PTS-specific runner (warm-up + MARL + LLM)
├── api_fuzzer_universal.py        # Universal runner — works on any API
│
├── spec/
│   └── pts-spec.json              # Saved PTS OpenAPI spec
│
├── rc-fuzzer/
│   └── spec/
│       └── restcountries-spec.json  # Hand-written spec for REST Countries
│
├── state/                         # Generated at runtime (PTS-specific)
│   ├── endpoints.json             # 67 parsed endpoints with cluster labels
│   ├── deps.json                  # 713 static dependency edges
│   ├── clusters.json              # 6 clusters + exploration order
│   ├── rl_qtable.json             # RL operation agent Q-table
│   ├── value_agent_qtable.json    # LLM value agent Q-table + cache
│   ├── graph_edges.json           # All edges with confidence + confirmed flags
│   ├── graph_runtime.gexf         # Full graph for Gephi
│   ├── dependency_graph_v2.png    # Visual output (3 edge layers)
│   ├── value_store.json           # All values extracted from API responses
│   └── call_log.json              # Full HTTP call history
│
├── results/                       # Output from universal fuzzer runs
│   └── {api_name}/
│       ├── dependency_graph.png
│       ├── graph_edges.json
│       ├── graph.gexf
│       ├── call_log.json
│       └── value_store.json
│
└── step files (run once for PTS setup):
    ├── parser.py       → step1_parse.py   — parse spec
    ├── ml_depen.py     → step2_ml_deps.py — TF-IDF deps
    ├── cluster.py      → step3_cluster.py — KMeans cluster
    ├── agent.py        → step4_rl_agent.py — RL dry-run test
    └── fuzzer.py       — smoke test executor
```

---

## Architecture

### Two RL Agents (MARL)

**Agent 1 — RL Operation Agent**
- Decides *which endpoint to call next*
- Epsilon-greedy Q-learning over endpoint index
- State: `(current_cluster, auth_available, last_status_bucket, exploration_phase)`
- Rewards: `+15` first visit · `+30` server error · `+10` new dep · `+5` new value · `-5` bad request · `-2` redundant

**Agent 2 — LLM Value Agent**
- Decides *how to generate the request body* for POST/PUT endpoints
- Calls Groq Llama-3.1-8b-instant with structured JSON-only prompt
- Three strategies: `realistic` / `minimal` / `boundary`
- Caches successful bodies — zero LLM calls after episode 1 for known endpoints
- Has its own Q-table learning which strategy works best per cluster

### Exploration Phases

The RL loop automatically phases exploration:

| Phase | Episodes | Focus | Rationale |
|-------|----------|-------|-----------|
| AUTH | 0–15% | Authenticate | Must establish session before any writes |
| CREATE | 15–45% | POST endpoints | Creates resources, fills value store with real IDs |
| READ | 45–75% | GET endpoints | Uses collected IDs to confirm dep chains |
| DELETE | 75–100% | DELETE endpoints | Tests cleanup, confirms delete dep chains |

### Dependency Confirmation Logic

```python
# After every API call:

# 1. Confirm static deps (grey → blue)
for dep in static_deps:
    if dep.producer in visited AND dep.producer_field in value_store:
        mark_confirmed(dep)  # grey → blue

# 2. Discover runtime deps (brand new green edges)
for new_field in (value_store_now - value_store_before):
    for endpoint in all_endpoints:
        if endpoint.has_param(new_field):
            add_runtime_edge(current_endpoint, endpoint, new_field)
```

---

## Results

### Project Tracking System (PTS) — 67 endpoints

| Version | Episodes | Coverage | Confirmed Deps | Runtime Deps | LLM Parse Rate |
|---------|----------|----------|---------------|-------------|----------------|
| v1 — dumb filler | 10 | 82.1% (55/67) | 306 | 20 | — |
| v2 — LLM bad prompt | 10 | 74.6% (50/67) | 296 | 16 | 37.7% |
| v2 — LLM fixed | 10 | 82.1% (55/67) | 311 | 20 | 96.3% |
| **v2 final** | **30** | **97.0% (65/67)** | **311** | **20** | **100%** |
| AutoRestTest (reported) | time-budget | ~70–85% | not reported | not tracked | — |

### Key Findings on PTS

- **97% endpoint coverage** in 30 episodes — matching or beating AutoRestTest
- **311 confirmed dependencies** out of 713 static candidates (43.6% confirmation rate)
- **20 runtime-discovered dependencies** not present in the OAS spec
- **100% LLM parse rate** with only 26 total API calls (cached after episode 1)
- Notable discovery: `GET /assignments → GET /employees/data/department/{departmentId}` via `departmentId` — a cross-resource dependency never documented in the spec

---

## Comparison with Existing Tools

| Dimension | This Framework | AutoRestTest | RESTler |
|-----------|---------------|-------------|---------|
| Primary goal | Build dependency graph | Find bugs + coverage | Find bugs |
| Graph output | ✅ GEXF + PNG + JSON | ❌ Internal only | ❌ Grammar file only |
| Confidence tiers | ✅ 3 tiers (static/confirmed/runtime) | ❌ Binary | ❌ None |
| Runtime dep tracking | ✅ Explicit green edges | ❌ Implicit | ❌ None |
| API clustering | ✅ KMeans/tag-based | ❌ None | ❌ None |
| LLM for body gen | ✅ Free (Groq) | ✅ Paid (OpenAI) | ❌ None |
| Swagger 2.0 | ✅ Yes | ❌ OAS 3.0 only | ✅ Yes |
| Coverage on PTS | ✅ 97% | ~78% | ~60% |
| Cost | ✅ Free | 💲 OpenAI API | ✅ Free |

---

## Configuration

Edit these constants at the top of `main.py`:

```python
EPISODES     = 30        # number of learning episodes
STEPS_PER_EP = 20        # API calls per episode
BASE_URL     = "http://localhost:8080"
AUTH_USER    = "admin"
AUTH_PASS    = "admin0000"
GROQ_KEY     = "gsk_..."  # your Groq API key
```

For the universal fuzzer, all config is entered interactively.

**Recommended: move Groq key to environment variable**
```bash
# Windows
setx GROQ_KEY "gsk_your_key_here"

# Mac/Linux
export GROQ_KEY="gsk_your_key_here"
```

Then in code: `GROQ_KEY = os.environ.get("GROQ_KEY", "")`

---

## Tested APIs

| API | Type | Status | Coverage |
|-----|------|--------|----------|
| Project Tracking System | Spring Boot (CRUD) | ✅ Done | 97% |
| REST Countries | Live public REST | 🔄 In progress | — |
| YouTubeMock | Mock API | 📋 Planned | — |
| FDIC Banks | Live public REST | 📋 Planned | — |
| PersonController | Spring Boot + MongoDB | 📋 Planned | — |
| LanguageTool | Java service | 📋 Planned | — |
| Spotify Web API | Complex + OAuth2 | 📋 Planned | — |

---

## Reading the graph_edges.json Output

```json
{
  "producer":   "GET /app/api/assignments",
  "consumer":   "GET /app/api/employees/data/department/{departmentId}",
  "confidence": "runtime",
  "confirmed":  true,
  "field":      "departmentId"
}
```

| Field | Values | Meaning |
|-------|--------|---------|
| `confidence` | `high` / `medium` / `structural` / `runtime` | How the dependency was found |
| `confirmed` | `true` / `false` | Whether runtime execution confirmed it |
| `field` | string | The field name that flows between the two endpoints |

Filter for only runtime-confirmed deps:
```python
import json
edges = json.load(open("state/graph_edges.json"))
confirmed = [e for e in edges if e["confirmed"] and e["confidence"] == "runtime"]
print(f"Runtime-discovered: {len(confirmed)}")
```

---

## Known Limitations

- **POST/PUT 400s**: Some endpoints return 400 even with LLM-generated bodies because the server expects deeply nested objects that the LLM doesn't fully infer from param names alone
- **Q-table size**: Only 9 distinct states in current encoding — richer state space will improve learning
- **TF-IDF vs embeddings**: TF-IDF misses semantic synonyms (`user_identifier` ≠ `userId`). Upgrade path: `sentence-transformers`
- **PTS password reset required**: H2 in-memory DB resets on every server restart — must reset admin password via H2 console each time

---

## Roadmap

- [ ] Add warm-up pass to universal fuzzer
- [ ] Move Groq key to environment variable
- [ ] Replace TF-IDF with sentence-transformers for semantic field matching
- [ ] Richer RL state encoding (add confirmed count, value store size)
- [ ] Explicit value provenance tracking (know which endpoint produced each value)
- [ ] Test on REST Countries, YouTubeMock, FDIC
- [ ] GNN layer for structural dependency pattern learning
- [ ] Benchmark results across all 12 planned APIs

---

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| HTTP execution | `requests` + `Session` | Session cookie persistence for auth |
| Dependency graph | `networkx` | Graph operations, GEXF export |
| ML similarity | `scikit-learn` TF-IDF | Field name matching, fast, no GPU needed |
| Clustering | `scikit-learn` KMeans | Unsupervised endpoint grouping |
| Visualisation | `matplotlib` | Ring layout, 3-layer edge rendering |
| LLM value gen | `groq` + Llama-3.1-8b | Free, fast, strong JSON generation |
| RL | Pure Python Q-table | Simple, interpretable, no heavy library |

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

This framework was built as a research miniproject exploring automated API dependency discovery. It draws inspiration from:

- **RESTler** (Microsoft Research) — pioneer of grammar-based REST fuzzing
- **RestTestGen** (University of Verona) — ODG-based dependency detection
- **AutoRestTest** (ICSE 2024) — MARL + LLM for REST testing
- **Morest** and **KAT** — runtime dependency tracking approaches

---

<div align="center">
Built with Python · Powered by Groq Llama-3.1 · Visualised with NetworkX + Matplotlib
</div>
