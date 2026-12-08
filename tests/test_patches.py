"""Regression tests for the dependency-confirmation / Spotify patches.

Run with:  python -m pytest tests/test_patches.py -q
No network, LLM, Neo4j or Qdrant needed.
"""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from fuzzer.agents.auth import AuthAgent
from fuzzer.agents.base import AgentError
from fuzzer.agents.dependency import mine_response
from fuzzer.agents.executor import ExecutorAgent
from fuzzer.agents.payload_gen import PayloadGenAgent
from fuzzer.agents.flow import FlowUse, ValueStore, collect_identifier_field_names, param_noun, resolve_overrides
from fuzzer.config import resolve_env_refs
from fuzzer.orchestrator import _apply_exclusions, _op_key
from fuzzer.agents.dependency import cap_candidates_per_consumer, constraint_match, crud_match, is_rate_limit_sensitive_op, merge_edges, static_schema_match
from fuzzer.agents.oracle import (
    SQLI_FALSE_PAYLOADS,
    SQLI_TRUE_PAYLOADS,
    TIME_BASED_SQLI_PAYLOADS,
    OracleAgent,
    check_mass_assignment,
    check_schema_violation,
    check_ssrf_acceptance,
    classify_sqli_boolean_probe,
    classify_time_based_sqli,
)
from fuzzer.orchestrator import (
    _FlowCtx,
    _control_probe,
    _maybe_verify_mass_assignment_followup,
    _run_bola_probes,
    _run_rate_limit_verification,
    _run_sqli_verification,
)
from fuzzer.models import IR, Response, Schema
from fuzzer.models import (
    AuthContext,
    AuthScheme,
    BugSeverity,
    ConfirmationTier,
    DependencyEdge,
    EdgeType,
    FuzzerState,
    Operation,
    ParamLocation,
    Parameter,
    Request,
    Schema,
)


def _op(op_id: str, method: str, path: str, params: list[Parameter] | None = None) -> Operation:
    return Operation(service="svc", op_id=op_id, method=method, path=path, parameters=params or [])


def _path_param(name: str) -> Parameter:
    return Parameter(
        name=name, location=ParamLocation.PATH, required=True, schema=Schema(type="string")
    )


def _run(coro):
    return asyncio.run(coro)


# -- mine_response: a producer's own response must not confirm its edges ------


def test_mine_response_ignores_the_producers_own_values():
    edge = DependencyEdge(
        from_op="A", to_op="B", edge_type=EdgeType.STATIC_SCHEMA, confidence=0.5, discovery_method="t"
    )
    produced = {"A.id": "abc123"}  # just recorded from A's own response
    assert mine_response({"id": "abc123"}, [edge], produced, current_op="A") == []


# -- flow: resource-noun matching on Spotify-shaped data ----------------------


def test_param_noun_for_spotify_shapes():
    assert param_noun(_op("x", "GET", "/albums/{id}", [_path_param("id")]), "id") == "album"
    assert param_noun(_op("x", "GET", "/playlists/{playlist_id}"), "playlist_id") == "playlist"
    assert param_noun(_op("x", "GET", "/albums"), "ids") == "album"
    assert param_noun(_op("x", "GET", "/me/tracks/contains"), "ids") == "track"
    assert param_noun(_op("x", "GET", "/search"), "q") is None


def test_value_store_routes_values_by_resource_type():
    store = ValueStore()
    producer = _op("new-releases", "GET", "/browse/new-releases")
    store.record(
        producer,
        {"albums": {"items": [{"id": "ALBUM1", "type": "album"}]}, "artists": [{"id": "ART1", "type": "artist"}]},
    )
    consumer = _op("get-album", "GET", "/albums/{id}", [_path_param("id")])
    overrides, uses = resolve_overrides(consumer, store, {}, set(), {})
    assert overrides == {"id": "ALBUM1"}
    assert uses[0].group.op_id == "new-releases"

    artist = _op("get-artist", "GET", "/artists/{id}", [_path_param("id")])
    overrides, _ = resolve_overrides(artist, store, {}, set(), {})
    assert overrides == {"id": "ART1"}


def test_refuted_producer_is_not_retried_and_tried_groups_rotate():
    store = ValueStore()
    store.record(_op("p", "GET", "/albums"), {"items": [{"id": "A1", "type": "album"}]})
    consumer = _op("c", "GET", "/albums/{id}", [_path_param("id")])
    _, uses = resolve_overrides(consumer, store, {}, set(), {})
    assert uses
    tried = {("c", "id"): {uses[0].group.key}}
    assert resolve_overrides(consumer, store, {}, set(), tried)[0] == {}
    assert resolve_overrides(consumer, store, {}, {("c", "id", "p")}, {})[0] == {}


# -- executor: 429 handling and auth-failure abort ----------------------------


def _executor(handler, **cfg):
    settings = SimpleNamespace(
        agents={"executor": {"retry_backoff_seconds": 0, "min_request_interval_seconds": 0, **cfg}},
        knowledge={},
    )
    executor = ExecutorAgent(settings)
    executor._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return executor


def _request() -> Request:
    return Request(
        request_id="r1",
        op_id="op",
        method="GET",
        url="https://api.test/v1/x",
        headers={},
        query_params={},
        body=None,
        auth_context=AuthContext(scheme=AuthScheme.BEARER, token="t"),
        generation_strategy="grammar",
    )


def test_short_retry_after_is_waited_out_and_retried():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"ok": True})

    response = _run(_executor(handler).send(_request()))
    assert response.status_code == 200 and len(calls) == 2


def test_huge_retry_after_aborts_the_run_without_sleeping():
    executor = _executor(lambda r: httpx.Response(429, headers={"Retry-After": "86400"}))
    response = _run(executor.send(_request()))
    assert response.status_code == 429
    assert "rate limited" in executor.abort_reason
    with pytest.raises(AgentError):
        _run(executor.send(_request()))


def test_repeated_401_trips_auth_abort():
    executor = _executor(lambda r: httpx.Response(401), auth_failure_abort_threshold=3)
    for i in range(3):
        executor._circuit_breaker_failures.clear()  # isolate from per-op breaker
        _run(executor.send(_request()))
    assert "authentication keeps failing" in executor.abort_reason


# -- auth: refresh-token mode -------------------------------------------------


def _patch_token_endpoint(monkeypatch, handler):
    real = httpx.AsyncClient

    class Patched(real):
        def __init__(self, *a, **kw):
            kw["transport"] = httpx.MockTransport(handler)
            super().__init__(*a, **kw)

    monkeypatch.setattr("fuzzer.agents.auth.httpx.AsyncClient", Patched)


def test_refresh_token_mode_refreshes_rotates_and_uses_basic_auth(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        n = len(seen)
        return httpx.Response(
            200,
            json={
                "access_token": f"access{n}",
                "expires_in": 3600,
                "token_type": "Bearer",
                **({"refresh_token": "rotated"} if n == 1 else {}),
            },
        )

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH_MODE", "refresh_token")
    monkeypatch.setenv("AUTH_TOKEN_URL", "https://accounts.test/api/token")
    monkeypatch.setenv("AUTH_CLIENT_ID", "cid")
    monkeypatch.setenv("AUTH_CLIENT_SECRET", "secret")
    monkeypatch.setenv("AUTH_REFRESH_TOKEN", "original")

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    state = FuzzerState()
    state.ir = SimpleNamespace(security_schemes={})
    state = _run(agent.run(state))
    assert state.auth_context.token == "access1"

    expected = "Basic " + base64.b64encode(b"cid:secret").decode()
    assert seen[0].headers["authorization"] == expected
    assert b"refresh_token=original" in seen[0].content

    refreshed = _run(agent.refresh_current())  # the 401 path
    assert refreshed.token == "access2"
    assert b"refresh_token=rotated" in seen[1].content  # rotated token adopted
    assert refreshed.refresh_token == "rotated"  # and carried forward


def test_ensure_fresh_refreshes_expiring_tokens_and_adopts_newer_context(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"access_token": "fresh", "expires_in": 3600})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH_MODE", "client_credentials")
    monkeypatch.setenv("AUTH_TOKEN_URL", "https://accounts.test/api/token")
    monkeypatch.setenv("AUTH_CLIENT_ID", "cid")
    monkeypatch.setenv("AUTH_CLIENT_SECRET", "secret")

    agent = AuthAgent(SimpleNamespace(agents={"auth": {"token_refresh_margin_seconds": 60}}, knowledge={}, llm={}))
    agent._active_scheme = AuthScheme.OAUTH2_CLIENT_CREDENTIALS
    state = FuzzerState()
    state.auth_context = AuthContext(
        scheme=AuthScheme.OAUTH2_CLIENT_CREDENTIALS,
        token="stale",
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=5),
    )
    _run(agent.ensure_fresh(state))
    assert state.auth_context.token == "fresh"


def test_unknown_auth_mode_is_rejected():
    with pytest.raises(AgentError):
        AuthAgent._scheme_for_mode("nonsense", {})


# -- config: unset ${VAR} must not become "" -----------------------------------


def test_unset_env_refs_are_dropped_so_defaults_apply(monkeypatch):
    monkeypatch.delenv("NOPE_NOT_SET", raising=False)
    monkeypatch.setenv("IS_SET", "value")
    resolved = resolve_env_refs({"a": "${NOPE_NOT_SET}", "b": "${IS_SET}", "c": ["${NOPE_NOT_SET}", "x"]})
    assert resolved == {"b": "value", "c": ["x"]}
    assert resolve_env_refs("${NOPE_NOT_SET}") == ""  # legacy scalar behaviour kept


# -- orchestrator: operation allowlist ----------------------------------------


def test_op_key_ignores_placeholder_names():
    assert _op_key("get", "/playlists/{playlist_id}/images") == _op_key("GET", "/playlists/{id}/images")


def test_include_operations_keeps_only_listed_operations_and_their_edges():
    ops = [
        _op("pl", "GET", "/playlists/{playlist_id}"),
        _op("album", "GET", "/albums/{id}"),
        _op("del", "DELETE", "/albums/{id}"),
        _op("browse", "GET", "/browse/new-releases"),
    ]
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=ops)
    state.dependency_edges = [
        DependencyEdge(from_op="browse", to_op="album", edge_type=EdgeType.STATIC_SCHEMA, confidence=0.9, discovery_method="t"),
        DependencyEdge(from_op="pl", to_op="album", edge_type=EdgeType.STATIC_SCHEMA, confidence=0.9, discovery_method="t"),
    ]
    removed = _apply_exclusions(
        state, {"include_operations": ["GET /playlists/{id}", "GET /albums/{id}"]}
    )
    assert removed == 2
    assert [op.op_id for op in state.ir.operations] == ["pl", "album"]
    assert [(e.from_op, e.to_op) for e in state.dependency_edges] == [("pl", "album")]
    assert state.known_edge_pairs == ["pl->album"]


# -- dependency: CRUD edges and bidirectional conflict resolution ------------


def _ir(ops):
    return IR(service_name="svc", version="1.0", base_url="https://api.test", operations=ops, security_schemes={})


def test_crud_match_links_creator_to_id_scoped_operations():
    ops = [
        _op("create-album", "POST", "/albums"),
        _op("get-album", "GET", "/albums/{id}", [_path_param("id")]),
        _op("delete-album", "DELETE", "/albums/{id}", [_path_param("id")]),
        _op("search", "POST", "/search"),  # action-oriented POST: no resource created
    ]
    edges = crud_match(_ir(ops))
    pairs = {(e.from_op, e.to_op, e.edge_type.value) for e in edges}
    assert ("create-album", "get-album", "crud") in pairs
    assert ("create-album", "delete-album", "crud") in pairs
    assert not any(e.from_op == "search" for e in edges)


def test_merge_edges_resolves_bidirectional_conflict_by_priority():
    weak_forward = DependencyEdge(
        from_op="A", to_op="B", edge_type=EdgeType.STATIC_SCHEMA, confidence=0.6, discovery_method="static_schema"
    )
    strong_reverse = DependencyEdge(
        from_op="B", to_op="A", edge_type=EdgeType.CRUD, confidence=0.9, discovery_method="crud"
    )
    merged = merge_edges([weak_forward, strong_reverse])
    assert len(merged) == 1
    assert (merged[0].from_op, merged[0].to_op) == ("B", "A")


def test_merge_edges_same_priority_tiebreak_uses_confidence():
    a_to_b = DependencyEdge(
        from_op="A", to_op="B", edge_type=EdgeType.STATIC_SCHEMA, confidence=0.55, discovery_method="static_schema"
    )
    b_to_a = DependencyEdge(
        from_op="B", to_op="A", edge_type=EdgeType.SEMANTIC, confidence=0.95, discovery_method="semantic"
    )
    merged = merge_edges([a_to_b, b_to_a])
    assert len(merged) == 1
    assert (merged[0].from_op, merged[0].to_op) == ("B", "A")


# -- oracle: mass assignment and SSRF-acceptance detectors --------------------


def _resp(status, body=None, headers=None):
    return Response(
        request_id="r", op_id="op", status_code=status, headers=headers or {}, body=body,
        latency_ms=1.0, timestamp=datetime.now(timezone.utc),
    )


def test_mass_assignment_flagged_only_when_echoed_back():
    op = _op("create-user", "POST", "/users")
    op.request_body = Schema(type="object", properties={"name": Schema(type="string")})
    req = Request(
        request_id="r", op_id="create-user", method="POST", url="https://api.test/users",
        headers={}, query_params={}, body={"name": "a", "isAdmin": True},
        auth_context=None, generation_strategy="grammar",
    )
    assert check_mass_assignment(req, _resp(201, {"name": "a"}), op) is None  # dropped: not a bug
    hit = check_mass_assignment(req, _resp(201, {"name": "a", "isAdmin": True}), op)
    assert hit == {"field": "isAdmin", "value": True}


def test_mass_assignment_ignores_declared_fields():
    op = _op("create-user", "POST", "/users")
    op.request_body = Schema(type="object", properties={"role": Schema(type="string")})  # declared!
    req = Request(
        request_id="r", op_id="create-user", method="POST", url="https://api.test/users",
        headers={}, query_params={}, body={"role": "admin"}, auth_context=None, generation_strategy="grammar",
    )
    assert check_mass_assignment(req, _resp(201, {"role": "admin"}), op) is None


def test_ssrf_acceptance_flags_internal_host_but_not_public_one():
    req_internal = Request(
        request_id="r", op_id="op", method="POST", url="https://api.test/webhooks",
        headers={}, query_params={}, body={"callbackUrl": "http://169.254.169.254/latest/meta-data/"},
        auth_context=None, generation_strategy="grammar",
    )
    assert check_ssrf_acceptance(req_internal, _resp(200)) == {
        "field": "callbackUrl", "host": "169.254.169.254", "status": 200
    }
    req_public = Request(
        request_id="r", op_id="op", method="POST", url="https://api.test/webhooks",
        headers={}, query_params={}, body={"callbackUrl": "https://example.com/hook"},
        auth_context=None, generation_strategy="grammar",
    )
    assert check_ssrf_acceptance(req_public, _resp(200)) is None


# -- auth: second identity for BOLA probing -----------------------------------


def test_second_identity_none_when_auth2_mode_unset(monkeypatch):
    monkeypatch.delenv("AUTH2_MODE", raising=False)
    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    assert _run(agent.acquire_second_identity()) is None


def test_second_identity_static_token(monkeypatch):
    monkeypatch.setenv("AUTH2_MODE", "static_token")
    monkeypatch.setenv("AUTH2_STATIC_TOKEN", "second-user-token")
    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    ctx = _run(agent.acquire_second_identity())
    assert ctx.token == "second-user-token" and ctx.scheme == AuthScheme.BEARER


def test_second_identity_client_credentials_falls_back_to_auth1_client(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"access_token": "second-app-token", "expires_in": 3600})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH2_MODE", "client_credentials")
    monkeypatch.setenv("AUTH2_TOKEN_URL", "https://accounts.test/api/token")
    monkeypatch.delenv("AUTH2_CLIENT_ID", raising=False)
    monkeypatch.delenv("AUTH2_CLIENT_SECRET", raising=False)
    monkeypatch.setenv("AUTH_CLIENT_ID", "shared-cid")
    monkeypatch.setenv("AUTH_CLIENT_SECRET", "shared-secret")

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    ctx = _run(agent.acquire_second_identity())
    assert ctx.token == "second-app-token"
    expected = "Basic " + base64.b64encode(b"shared-cid:shared-secret").decode()
    assert seen[0].headers["authorization"] == expected


def test_second_identity_unknown_mode_raises(monkeypatch):
    monkeypatch.setenv("AUTH2_MODE", "nonsense")
    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    with pytest.raises(AgentError):
        _run(agent.acquire_second_identity())


# -- orchestrator: BOLA probing -----------------------------------------------


class _FakeExecutor:
    """Minimal executor stub: records which auth token each request carried."""

    def __init__(self, status_by_token):
        self.status_by_token = status_by_token
        self.sent = []
        self.abort_reason = None

    async def send(self, request):
        self.sent.append(request)
        token = request.auth_context.token if request.auth_context else None
        status = self.status_by_token.get(token, 404)
        return _resp(status, {"id": "owned-by-a"})


class _FakePayloadGen:
    async def build_probe_request(self, op, state, overrides):
        return Request(
            request_id="r", op_id=op.op_id, method=op.method, url=f"https://api.test{op.path}",
            headers={}, query_params={}, body=None, auth_context=state.auth_context,
            generation_strategy="flow_probe",
        )


def _bola_ctx(store, second_identity, consumer_op, producer_op=None):
    producer_op = producer_op or _op("create-playlist", "POST", "/playlists")  # owned: created by primary identity
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=[producer_op, consumer_op])
    state.auth_context = AuthContext(scheme=AuthScheme.BEARER, token="primary-token")
    state.graph_state.budget_remaining = 100
    executor = _FakeExecutor({"second-token": 200})
    agents = {
        "executor": executor,
        "payload_gen": _FakePayloadGen(),
        "dependency": SimpleNamespace(neo4j=None),
    }
    ctx = _FlowCtx(
        state=state, agents=agents, valid_mode=True, control_probe=False,
        edge_index={}, known_pairs=set(), second_identity=second_identity,
    )
    ops_by_id = {op.op_id: op for op in state.ir.operations}
    return ctx, state, agents, executor, ops_by_id


def test_bola_probe_flags_accepted_cross_identity_access():
    store = ValueStore()
    store.record(_op("create-playlist", "POST", "/playlists"), {"id": "PL123", "type": "playlist"})
    consumer = _op("get-playlist", "GET", "/playlists/{id}", [_path_param("id")])
    second_identity = AuthContext(scheme=AuthScheme.BEARER, token="second-token")
    ctx, state, agents, executor, ops_by_id = _bola_ctx(store, second_identity, consumer)

    found = _run(_run_bola_probes(ctx, agents, store, ops_by_id, max_requests=10))

    assert found == 1
    assert len(state.bugs_found) == 1
    bug = state.bugs_found[0]
    assert bug.type == "bola" and bug.operation == "get-playlist"
    assert bug.evidence["value"] == "PL123"
    assert state.auth_context.token == "primary-token"  # restored after the probe
    assert executor.sent[0].auth_context.token == "second-token"  # but sent as identity B


def test_bola_probe_no_finding_when_second_identity_is_rejected():
    store = ValueStore()
    store.record(_op("create-playlist", "POST", "/playlists"), {"id": "PL123", "type": "playlist"})
    consumer = _op("get-playlist", "GET", "/playlists/{id}", [_path_param("id")])
    rejecting_identity = AuthContext(scheme=AuthScheme.BEARER, token="correctly-rejected-token")
    ctx, state, agents, executor, ops_by_id = _bola_ctx(store, rejecting_identity, consumer)

    found = _run(_run_bola_probes(ctx, agents, store, ops_by_id, max_requests=10))

    assert found == 0
    assert state.bugs_found == []


def test_bola_probe_skipped_without_second_identity():
    store = ValueStore()
    consumer = _op("get-playlist", "GET", "/playlists/{id}", [_path_param("id")])
    ctx, state, agents, executor, ops_by_id = _bola_ctx(store, None, consumer)

    found = _run(_run_bola_probes(ctx, agents, store, ops_by_id, max_requests=10))

    assert found == 0 and executor.sent == []


def test_bola_probe_respects_max_requests_cap():
    store = ValueStore()
    store.record(_op("p", "POST", "/playlists"), {"id": "PL1", "type": "playlist"})  # owned: created by primary
    ops = [_op(f"get-playlist-{i}", "GET", "/playlists/{id}", [_path_param("id")]) for i in range(5)]
    second_identity = AuthContext(scheme=AuthScheme.BEARER, token="second-token")
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=ops)
    state.auth_context = AuthContext(scheme=AuthScheme.BEARER, token="primary-token")
    state.graph_state.budget_remaining = 100
    executor = _FakeExecutor({"second-token": 200})
    agents = {"executor": executor, "payload_gen": _FakePayloadGen(), "dependency": SimpleNamespace(neo4j=None)}
    ctx = _FlowCtx(
        state=state, agents=agents, valid_mode=True, control_probe=False,
        edge_index={}, known_pairs=set(), second_identity=second_identity,
    )
    ops_by_id = {op.op_id: op for op in ops} | {"p": _op("p", "POST", "/playlists")}
    found = _run(_run_bola_probes(ctx, agents, store, ops_by_id, max_requests=2))
    assert len(executor.sent) == 2 and found == 2


def test_bola_probe_skips_resources_with_no_plausible_owner():
    """The actual fix: a public catalog id sourced from a public search/browse
    endpoint should never be probed for BOLA -- there's no owner to violate."""
    store = ValueStore()
    store.record(_op("search", "GET", "/search"), {"id": "ALBUM1", "type": "album"})  # public, not owned
    consumer = _op("get-album", "GET", "/albums/{id}", [_path_param("id")])
    second_identity = AuthContext(scheme=AuthScheme.BEARER, token="second-token")
    ctx, state, agents, executor, ops_by_id = _bola_ctx(store, second_identity, consumer, producer_op=None)
    ops_by_id["search"] = _op("search", "GET", "/search")
    state.ir.operations.append(ops_by_id["search"])

    found = _run(_run_bola_probes(ctx, agents, store, ops_by_id, max_requests=10))

    assert found == 0 and executor.sent == []  # never even sent -- not just "not flagged"


def test_bola_probe_tests_me_scoped_consumer_even_from_a_get_producer():
    store = ValueStore()
    store.record(_op("list-my-playlists", "GET", "/me/playlists"), {"id": "PL9", "type": "playlist"})
    consumer = _op("get-playlist", "GET", "/playlists/{id}", [_path_param("id")])
    second_identity = AuthContext(scheme=AuthScheme.BEARER, token="second-token")
    ctx, state, agents, executor, ops_by_id = _bola_ctx(store, second_identity, consumer, producer_op=None)
    producer = _op("list-my-playlists", "GET", "/me/playlists")
    ops_by_id["list-my-playlists"] = producer
    state.ir.operations.append(producer)

    found = _run(_run_bola_probes(ctx, agents, store, ops_by_id, max_requests=10))

    assert found == 1  # /me/ origin is enough, even though the producer itself is a GET


def test_static_schema_match_gates_qualified_near_matches_by_resource():
    """A fuzzy (non-exact) qualified id match across unrelated resources
    should be rejected, even though both names end in "Id"."""
    get_order = _op("get-order", "GET", "/orders/{id}", [_path_param("id")])
    get_order.responses = {}
    producer = _op("list-reviews", "GET", "/reviews")
    # response field "reviewerId" vs consumer param "ownerId": similar enough
    # in shape (both end "Id") but name_sim is well under 1.0 and the nouns
    # ("reviewer" vs "owner") don't match -- should NOT produce an edge.
    consumer = _op("get-owner-profile", "GET", "/owners/{ownerId}", [
        Parameter(name="ownerId", location=ParamLocation.PATH, required=True, schema=Schema(type="string"))
    ])
    ir = _ir([producer, consumer])
    import fuzzer.agents.dependency as dep

    orig = dep.collect_response_fields
    dep.collect_response_fields = lambda op: {"reviewerId": "string"} if op.op_id == "list-reviews" else {}
    try:
        edges = static_schema_match(ir)
    finally:
        dep.collect_response_fields = orig
    assert edges == []


def test_static_schema_match_keeps_exact_qualified_match_across_different_paths():
    """An EXACT qualified name match is kept even when the producer's path
    noun differs from the consumer's -- identical names are themselves
    strong evidence (e.g. a search result's "albumId" feeding an album
    lookup, even though "/search" itself names no resource)."""
    producer = _op("search", "GET", "/search")
    consumer = _op("get-album", "GET", "/albums/{albumId}", [
        Parameter(name="albumId", location=ParamLocation.PATH, required=True, schema=Schema(type="string"))
    ])
    ir = _ir([producer, consumer])
    import fuzzer.agents.dependency as dep

    orig = dep.collect_response_fields
    dep.collect_response_fields = lambda op: {"albumId": "string"} if op.op_id == "search" else {}
    try:
        edges = static_schema_match(ir)
    finally:
        dep.collect_response_fields = orig
    assert len(edges) == 1
    assert (edges[0].from_op, edges[0].to_op) == ("search", "get-album")


# -- dependency: constraint (enum) edges --------------------------------------


def test_constraint_match_links_status_writer_to_status_filtered_reader():
    status_enum = Schema(type="string", enum=["pending", "shipped", "cancelled"])
    update_order = _op("update-order", "PUT", "/orders/{id}", [_path_param("id")])
    update_order.request_body = Schema(type="object", properties={"status": status_enum})
    list_orders = _op("list-orders", "GET", "/orders", [
        Parameter(name="status", location=ParamLocation.QUERY, required=False, schema=status_enum)
    ])
    edges = constraint_match(_ir([update_order, list_orders]))
    assert len(edges) == 1
    e = edges[0]
    assert (e.from_op, e.to_op, e.edge_type.value) == ("update-order", "list-orders", "constraint")
    assert e.evidence["field"] == "status"
    assert set(e.evidence["enum"]) == {"pending", "shipped", "cancelled"}


def test_constraint_match_requires_shared_enum_values_and_resource():
    writer = _op("update-order", "PUT", "/orders/{id}", [_path_param("id")])
    writer.request_body = Schema(type="object", properties={"status": Schema(type="string", enum=["shipped"])})
    # Same field name, different resource (users, not orders): must not match.
    unrelated = _op("list-users", "GET", "/users", [
        Parameter(name="status", location=ParamLocation.QUERY, required=False, schema=Schema(type="string", enum=["active"]))
    ])
    assert constraint_match(_ir([writer, unrelated])) == []


# -- dependency: per-consumer candidate cap ------------------------------------


def test_cap_candidates_per_consumer_keeps_highest_confidence():
    edges = [
        DependencyEdge(from_op=f"p{i}", to_op="c", edge_type=EdgeType.STATIC_SCHEMA, confidence=c, discovery_method="t")
        for i, c in enumerate([0.9, 0.5, 0.95, 0.6, 0.7, 0.55, 0.65, 0.52])
    ]
    capped = cap_candidates_per_consumer(edges, max_per_consumer=3)
    assert {e.from_op for e in capped} == {"p2", "p0", "p4"}  # confidences 0.95, 0.9, 0.7


def test_cap_candidates_per_consumer_never_drops_runtime_verified_edges():
    static_edges = [
        DependencyEdge(from_op=f"p{i}", to_op="c", edge_type=EdgeType.STATIC_SCHEMA, confidence=0.9, discovery_method="t")
        for i in range(5)
    ]
    verified = DependencyEdge(from_op="pv", to_op="c", edge_type=EdgeType.RUNTIME_CONFIRMED, confidence=0.99, discovery_method="t")
    # max_per_consumer=2 total: the one verified edge always survives and
    # counts against that budget, leaving 1 of the 5 static edges.
    capped = cap_candidates_per_consumer(static_edges + [verified], max_per_consumer=2)
    assert verified in capped
    assert len(capped) == 2

    # When verified edges alone already exceed the budget, ALL of them are
    # still kept (never trimmed) -- only static candidates are ever dropped.
    verified2 = DependencyEdge(from_op="pv2", to_op="c", edge_type=EdgeType.RUNTIME_DISCOVERED, confidence=0.9, discovery_method="t")
    capped2 = cap_candidates_per_consumer(static_edges + [verified, verified2], max_per_consumer=1)
    assert verified in capped2 and verified2 in capped2
    assert not any(e.edge_type == EdgeType.STATIC_SCHEMA for e in capped2)


def test_cap_candidates_per_consumer_disabled_at_zero():
    edges = [
        DependencyEdge(from_op=f"p{i}", to_op="c", edge_type=EdgeType.STATIC_SCHEMA, confidence=0.5, discovery_method="t")
        for i in range(10)
    ]
    assert cap_candidates_per_consumer(edges, max_per_consumer=0) == edges


# -- flow: natural-key identifiers (not just id/uuid-named) -------------------


def test_param_noun_recognizes_any_required_path_param_as_an_identifier():
    # VAmPI-shaped: no "id" anywhere in the name, just a natural key.
    assert param_noun(_op("get-user", "GET", "/users/v1/{username}"), "username") == "user"
    assert param_noun(_op("get-book", "GET", "/books/v1/{book_title}"), "book_title") == "book"


def test_collect_identifier_field_names_reads_path_params_from_the_whole_spec():
    ops = [
        _op("get-user", "GET", "/users/v1/{username}", [
            Parameter(name="username", location=ParamLocation.PATH, required=True, schema=Schema(type="string"))
        ]),
        _op("list-books", "GET", "/books/v1"),
    ]
    names = collect_identifier_field_names(_ir(ops))
    assert names == {"username"}


def test_value_store_captures_natural_key_fields_when_given_identifier_names():
    store = ValueStore(identifier_names={"username"})
    producer = _op("list-users", "GET", "/users/v1")
    store.record(producer, {"users": [{"username": "alice"}, {"username": "bob"}]})

    consumer = _op("get-user", "GET", "/users/v1/{username}", [
        Parameter(name="username", location=ParamLocation.PATH, required=True, schema=Schema(type="string"))
    ])
    overrides, uses = resolve_overrides(consumer, store, {}, set(), {})
    assert overrides == {"username": "bob"}  # newest first
    assert uses[0].group.op_id == "list-users"


def test_value_store_ignores_natural_key_fields_without_identifier_names():
    """Without identifier_names (the pre-fix default), an unrecognized field
    name like "username" is still correctly ignored -- confirms the fix is
    additive, not a change to the generic id/uuid behavior."""
    store = ValueStore()  # no identifier_names passed
    producer = _op("list-users", "GET", "/users/v1")
    store.record(producer, {"users": [{"username": "alice"}]})
    assert len(store) == 0


# -- auth: login_endpoint mode (short-lived-token APIs like VAmPI) ------------


def test_login_endpoint_mode_posts_json_and_sets_assumed_expiry(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"status": "success", "auth_token": "fresh-jwt"})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH_MODE", "login_endpoint")
    monkeypatch.setenv("AUTH_LOGIN_URL", "http://localhost:5000/users/v1/login")
    monkeypatch.setenv("AUTH_USERNAME", "fuzzer1")
    monkeypatch.setenv("AUTH_PASSWORD", "Fuzz!Test123")
    monkeypatch.delenv("AUTH_LOGIN_TOKEN_FIELD", raising=False)

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    before = datetime.now(timezone.utc)
    ctx = _run(agent.acquire_token(AuthScheme.BEARER))

    assert ctx.token == "fresh-jwt" and ctx.scheme == AuthScheme.BEARER
    assert ctx.expires_at is not None
    assert before < ctx.expires_at <= before + timedelta(seconds=46)  # ~45s assumed TTL
    body = json.loads(seen[0].content)
    assert body == {"username": "fuzzer1", "password": "Fuzz!Test123"}


def test_login_endpoint_mode_logs_in_again_on_every_refresh(monkeypatch):
    """The whole point: no token is reused past its first use."""
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"auth_token": f"token-{len(calls)}"})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH_MODE", "login_endpoint")
    monkeypatch.setenv("AUTH_LOGIN_URL", "http://localhost:5000/users/v1/login")
    monkeypatch.setenv("AUTH_USERNAME", "fuzzer1")
    monkeypatch.setenv("AUTH_PASSWORD", "Fuzz!Test123")

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    agent._active_scheme = AuthScheme.BEARER
    first = _run(agent.acquire_token(AuthScheme.BEARER))
    second = _run(agent.refresh_current())
    assert first.token == "token-1" and second.token == "token-2"


def test_login_endpoint_mode_supports_nested_token_field(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"data": {"token": "nested-jwt"}})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH_MODE", "login_endpoint")
    monkeypatch.setenv("AUTH_LOGIN_URL", "http://localhost:5000/login")
    monkeypatch.setenv("AUTH_USERNAME", "u")
    monkeypatch.setenv("AUTH_PASSWORD", "p")
    monkeypatch.setenv("AUTH_LOGIN_TOKEN_FIELD", "data.token")

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    ctx = _run(agent.acquire_token(AuthScheme.BEARER))
    assert ctx.token == "nested-jwt"


def test_login_endpoint_mode_missing_credentials_raises(monkeypatch):
    monkeypatch.delenv("AUTH_LOGIN_URL", raising=False)
    monkeypatch.delenv("AUTH_STATIC_TOKEN", raising=False)
    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    with pytest.raises(AgentError):
        _run(agent.acquire_token(AuthScheme.BEARER))


def test_login_endpoint_mode_unconfigured_common_field_fallback(monkeypatch):
    """With AUTH_LOGIN_TOKEN_FIELD unset, common field names are tried in order."""
    def handler(request):
        return httpx.Response(200, json={"status": "success", "token": "classic-field-jwt"})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH_LOGIN_URL", "http://localhost:8080/login")
    monkeypatch.setenv("AUTH_USERNAME", "u")
    monkeypatch.setenv("AUTH_PASSWORD", "p")
    monkeypatch.delenv("AUTH_LOGIN_TOKEN_FIELD", raising=False)
    monkeypatch.delenv("AUTH_STATIC_TOKEN", raising=False)

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    ctx = _run(agent.acquire_token(AuthScheme.BEARER))
    assert ctx.token == "classic-field-jwt"


def test_second_identity_login_endpoint_falls_back_to_shared_url(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"auth_token": "second-user-jwt"})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH2_MODE", "login_endpoint")
    monkeypatch.delenv("AUTH2_LOGIN_URL", raising=False)
    monkeypatch.setenv("AUTH_LOGIN_URL", "http://localhost:5000/users/v1/login")  # shared fallback
    monkeypatch.setenv("AUTH2_USERNAME", "fuzzer2")
    monkeypatch.setenv("AUTH2_PASSWORD", "Fuzz!Test123")

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    ctx = _run(agent.acquire_second_identity())
    assert ctx.token == "second-user-jwt"
    body = json.loads(seen[0].content)
    assert body == {"username": "fuzzer2", "password": "Fuzz!Test123"}


# -- orchestrator: control probe now reports a finding, not just a skip ------


class _FakeExecutorSeq:
    """Returns one status per call, in order (for a sequence of probes)."""

    def __init__(self, statuses):
        self._statuses = list(statuses)
        self.sent = []
        self.abort_reason = None

    async def send(self, request):
        self.sent.append(request)
        return _resp(self._statuses.pop(0))


def _flow_ctx_for_control_probe(statuses):
    state = FuzzerState()
    state.graph_state.budget_remaining = 100
    executor = _FakeExecutorSeq(statuses)
    agents = {
        "executor": executor,
        "payload_gen": _FakePayloadGen(),
        "dependency": SimpleNamespace(neo4j=None),
    }
    ctx = _FlowCtx(
        state=state, agents=agents, valid_mode=True, control_probe=True,
        edge_index={}, known_pairs=set(),
    )
    return ctx, state, executor


def test_control_probe_records_a_bug_when_unvalidated():
    op = _op("update-email", "PUT", "/users/v1/{username}/email", [_path_param("username")])
    group = ValueStore(identifier_names={"username"})
    group.record(_op("register", "POST", "/users/v1/register"), {"username": "fuzzer1"})
    use = FlowUse(param="username", group=group.groups_for("register")[0], values=["fuzzer1"])
    ctx, state, executor = _flow_ctx_for_control_probe([204])  # control value ALSO accepted

    verdict = _run(_control_probe(ctx, op, {"username": "fuzzer1"}, use))

    assert verdict is False
    assert len(state.bugs_found) == 1
    bug = state.bugs_found[0]
    assert bug.type == "differential_validation_gap"
    assert bug.operation == "update-email"
    assert bug.evidence["field"] == "username"
    assert bug.confirmation_tier == ConfirmationTier.CONFIRMED


def test_control_probe_no_bug_when_correctly_rejected():
    op = _op("get-user", "GET", "/users/v1/{username}", [_path_param("username")])
    group = ValueStore(identifier_names={"username"})
    group.record(_op("register", "POST", "/users/v1/register"), {"username": "fuzzer1"})
    use = FlowUse(param="username", group=group.groups_for("register")[0], values=["fuzzer1"])
    ctx, state, executor = _flow_ctx_for_control_probe([404])  # control value correctly rejected

    verdict = _run(_control_probe(ctx, op, {"username": "fuzzer1"}, use))

    assert verdict is True
    assert state.bugs_found == []


def test_login_endpoint_mode_wins_over_a_stale_leftover_static_token(monkeypatch):
    """The exact bug a real run hit: AUTH_STATIC_TOKEN left over from an
    earlier setup must not silently override an explicit AUTH_MODE."""
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"auth_token": "fresh-jwt"})

    _patch_token_endpoint(monkeypatch, handler)
    monkeypatch.setenv("AUTH_MODE", "login_endpoint")
    monkeypatch.setenv("AUTH_LOGIN_URL", "http://localhost:5000/users/v1/login")
    monkeypatch.setenv("AUTH_USERNAME", "fuzzer1")
    monkeypatch.setenv("AUTH_PASSWORD", "Fuzz!Test123")
    monkeypatch.setenv("AUTH_STATIC_TOKEN", "an-old-dead-token-left-in-env")  # the trap

    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    state = FuzzerState()
    state.ir = SimpleNamespace(security_schemes={})
    state = _run(agent.run(state))

    assert state.auth_context.token == "fresh-jwt"  # NOT "an-old-dead-token-left-in-env"
    assert len(seen) == 1  # a real login call was made


def test_static_token_mode_still_works_and_is_explicit(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "static_token")
    monkeypatch.setenv("AUTH_STATIC_TOKEN", "a-real-token")
    monkeypatch.delenv("AUTH_LOGIN_URL", raising=False)
    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    state = FuzzerState()
    state.ir = SimpleNamespace(security_schemes={})
    state = _run(agent.run(state))
    assert state.auth_context.token == "a-real-token"


def test_auto_mode_still_falls_back_to_static_token_for_backward_compat(monkeypatch):
    """No AUTH_MODE declared at all, just a token -- the pre-login_endpoint
    behavior some setups still rely on."""
    monkeypatch.delenv("AUTH_MODE", raising=False)
    monkeypatch.setenv("AUTH_STATIC_TOKEN", "legacy-token")
    monkeypatch.delenv("AUTH_LOGIN_URL", raising=False)
    agent = AuthAgent(SimpleNamespace(agents={"auth": {}}, knowledge={}, llm={}))
    state = FuzzerState()
    state.ir = SimpleNamespace(security_schemes={"bearerAuth": {"type": "http", "scheme": "bearer"}})
    state = _run(agent.run(state))
    assert state.auth_context.token == "legacy-token"


# -- oracle: SQL injection differential/time-based classifiers ---------------


def test_boolean_sqli_classifier_confirms_the_vulnerable_pattern():
    baseline = _resp(200, {"title": "Real Book", "author": "A"})
    true_resp = _resp(200, {"title": "Other Book", "author": "B"})  # same shape as baseline
    false_resp = _resp(404, None)
    evidence = classify_sqli_boolean_probe(baseline, true_resp, false_resp)
    assert evidence is not None
    assert evidence["false_payload_status"] == 404


def test_boolean_sqli_classifier_no_finding_when_both_payloads_404():
    baseline = _resp(200, {"title": "Real Book"})
    assert classify_sqli_boolean_probe(baseline, _resp(404), _resp(404)) is None


def test_boolean_sqli_classifier_no_finding_without_a_successful_baseline():
    assert classify_sqli_boolean_probe(_resp(500), _resp(200, {"a": 1}), _resp(404)) is None


def test_boolean_sqli_classifier_no_finding_on_shape_mismatch():
    baseline = _resp(200, {"title": "Real Book"})
    true_resp = _resp(200, [1, 2, 3])  # wrong shape -- not a real "found" response
    assert classify_sqli_boolean_probe(baseline, true_resp, _resp(404)) is None


def test_time_based_sqli_classifier():
    assert classify_time_based_sqli(baseline_latency_ms=50.0, probe_latency_ms=3200.0) is True
    assert classify_time_based_sqli(baseline_latency_ms=50.0, probe_latency_ms=900.0) is False


# -- orchestrator: SQLi verification phase (Phase D) --------------------------


def _ir_with_base_url(ops):
    ir = _ir(ops)
    ir.base_url = "http://localhost:5000"
    return ir


def _sqli_ctx(handler, ops, identifier_names):
    settings = SimpleNamespace(
        agents={"payload_gen": {"probe_mode": "valid"}, "executor": {"min_request_interval_seconds": 0}},
        knowledge={},
    )
    executor = ExecutorAgent(settings)
    executor._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=5)
    payload_gen = PayloadGenAgent(settings)
    agents = {"executor": executor, "payload_gen": payload_gen, "dependency": SimpleNamespace(neo4j=None)}
    state = FuzzerState()
    state.ir = _ir_with_base_url(ops)
    state.auth_context = AuthContext(scheme=AuthScheme.BEARER, token="t")
    state.graph_state.budget_remaining = 100
    store = ValueStore(identifier_names=identifier_names)
    ctx = _FlowCtx(
        state=state, agents=agents, valid_mode=True, control_probe=False, edge_index={}, known_pairs=set()
    )
    return ctx, state, store, executor


def test_sqli_verification_detects_a_real_vulnerable_endpoint():
    op = _op("get-book", "GET", "/books/v1/{book_title}", [
        Parameter(name="book_title", location=ParamLocation.PATH, required=True, schema=Schema(type="string"))
    ])
    list_op = _op("list-books", "GET", "/books/v1")

    def handler(request):
        import urllib.parse
        title = urllib.parse.unquote(request.url.path.rsplit("/", 1)[-1])
        if title in SQLI_TRUE_PAYLOADS:
            return httpx.Response(200, json={"title": "Other", "author": "B"})
        if title in SQLI_FALSE_PAYLOADS:
            return httpx.Response(404)
        if title == "Real Book":
            return httpx.Response(200, json={"title": "Real Book", "author": "A"})
        return httpx.Response(404)

    ctx, state, store, executor = _sqli_ctx(handler, [list_op, op], {"book_title"})
    store.record(list_op, {"book_title": "Real Book", "author": "A"})

    bool_found, time_found = _run(
        _run_sqli_verification(ctx, ctx.agents, store, max_ops=5, attempt_time_based=False, max_time_based_ops=0)
    )

    assert bool_found == 1 and time_found == 0
    assert state.requests_sent == 3  # baseline, true, false -- nothing more
    assert len(state.bugs_found) == 1
    bug = state.bugs_found[0]
    assert bug.type == "sql_injection" and bug.confirmation_tier == ConfirmationTier.CONFIRMED
    assert bug.evidence["param"] == "book_title"


def test_sqli_verification_no_false_positive_on_safe_endpoint():
    op = _op("get-book", "GET", "/books/v1/{book_title}", [
        Parameter(name="book_title", location=ParamLocation.PATH, required=True, schema=Schema(type="string"))
    ])
    list_op = _op("list-books", "GET", "/books/v1")

    def handler(request):
        import urllib.parse
        title = urllib.parse.unquote(request.url.path.rsplit("/", 1)[-1])
        if title == "Real Book":  # literal match only -- not vulnerable
            return httpx.Response(200, json={"title": "Real Book", "author": "A"})
        return httpx.Response(404)

    ctx, state, store, executor = _sqli_ctx(handler, [list_op, op], {"book_title"})
    store.record(list_op, {"book_title": "Real Book", "author": "A"})

    bool_found, time_found = _run(
        _run_sqli_verification(ctx, ctx.agents, store, max_ops=5, attempt_time_based=False, max_time_based_ops=0)
    )

    assert bool_found == 0 and state.bugs_found == []


def test_sqli_verification_time_based_requires_reproduction_before_reporting():
    """Boolean-inconclusive (both payloads 404, like a literal lookup), but a
    stub executor reports every request carrying the chosen sleep payload as
    artificially slow and every baseline as fast -- simulates a real,
    reproducible time-based SQLi without actually sleeping in the test."""
    op = _op("get-book", "GET", "/books/v1/{book_title}", [
        Parameter(name="book_title", location=ParamLocation.PATH, required=True, schema=Schema(type="string"))
    ])
    list_op = _op("list-books", "GET", "/books/v1")

    def _mk(status, body, latency):
        return Response(
            request_id="r", op_id="op", status_code=status, headers={}, body=body,
            latency_ms=latency, timestamp=datetime.now(timezone.utc),
        )

    class LatencyExecutor:
        abort_reason = None

        def __init__(self):
            self.sent = []

        async def send(self, request):
            self.sent.append(request)
            import urllib.parse
            title = urllib.parse.unquote(request.url.rsplit("/", 1)[-1])  # request.url is a plain str
            if title == TIME_BASED_SQLI_PAYLOADS[0]:
                return _mk(200, {"title": "Real Book"}, 3200.0)
            if title == "Real Book":
                return _mk(200, {"title": "Real Book"}, 50.0)
            return _mk(404, None, 50.0)

    settings = SimpleNamespace(
        agents={"payload_gen": {"probe_mode": "valid"}, "executor": {}}, knowledge={}
    )
    payload_gen = PayloadGenAgent(settings)
    executor = LatencyExecutor()
    agents = {"executor": executor, "payload_gen": payload_gen, "dependency": SimpleNamespace(neo4j=None)}
    state = FuzzerState()
    state.ir = _ir_with_base_url([list_op, op])
    state.auth_context = AuthContext(scheme=AuthScheme.BEARER, token="t")
    state.graph_state.budget_remaining = 100
    store = ValueStore(identifier_names={"book_title"})
    store.record(list_op, {"book_title": "Real Book", "author": "A"})
    ctx = _FlowCtx(
        state=state, agents=agents, valid_mode=True, control_probe=False, edge_index={}, known_pairs=set()
    )

    bool_found, time_found = _run(
        _run_sqli_verification(ctx, agents, store, max_ops=5, attempt_time_based=True, max_time_based_ops=3)
    )

    assert bool_found == 0
    assert time_found == 1
    assert len(state.bugs_found) == 1
    assert state.bugs_found[0].type == "sql_injection_blind_time_based"
    assert state.bugs_found[0].confirmation_tier == ConfirmationTier.CONFIRMED


# -- oracle: schema_violation null-handling and severity weighting -----------


def test_schema_violation_does_not_flag_null_for_a_scalar_field():
    """The exact false-positive pattern from a real run: a nullable
    pagination cursor ("next") being null must never be flagged."""
    schema = Schema(type="object", properties={"next": Schema(type="string")})
    response = _resp(200, {"next": None})
    assert check_schema_violation(response, schema) == []


def test_schema_violation_still_flags_null_for_a_structured_field():
    schema = Schema(type="object", properties={"items": Schema(type="array", items=Schema(type="string"))})
    response = _resp(200, {"items": None})
    violations = check_schema_violation(response, schema)
    assert len(violations) == 1
    assert violations[0]["kind"] == "unexpected_null_for_structured_type"


def test_schema_violation_still_flags_a_genuine_type_mismatch():
    schema = Schema(type="object", properties={"popularity": Schema(type="integer")})
    response = _resp(200, {"popularity": "not a number"})
    violations = check_schema_violation(response, schema)
    assert len(violations) == 1
    assert violations[0]["kind"] == "type_mismatch"


def test_schema_violation_missing_required_field_is_tagged_separately():
    schema = Schema(type="object", properties={"label": Schema(type="string")}, required_fields=["label"])
    response = _resp(200, {})
    violations = check_schema_violation(response, schema)
    assert len(violations) == 1
    assert violations[0]["kind"] == "missing_required_field"


def test_oracle_agent_downgrades_severity_for_missing_field_only_violations():
    settings = SimpleNamespace(agents={"oracle": {"detectors": ["schema_violation"]}}, knowledge={})
    agent = OracleAgent(settings)
    op = _op("get-album", "GET", "/albums/{id}", [_path_param("id")])
    op.responses = {"200": Schema(type="object", properties={"label": Schema(type="string")}, required_fields=["label"])}
    request = Request(
        request_id="r", op_id="get-album", method="GET", url="https://api.test/albums/1",
        headers={}, query_params={}, body=None, auth_context=None, generation_strategy="grammar",
    )
    bugs = _run(agent.evaluate(request, _resp(200, {}), op))
    assert len(bugs) == 1
    assert bugs[0].severity == BugSeverity.LOW
    assert bugs[0].confirmation_tier == ConfirmationTier.STRONG_CANDIDATE


def test_oracle_agent_keeps_medium_severity_for_a_real_type_mismatch():
    settings = SimpleNamespace(agents={"oracle": {"detectors": ["schema_violation"]}}, knowledge={})
    agent = OracleAgent(settings)
    op = _op("get-album", "GET", "/albums/{id}", [_path_param("id")])
    op.responses = {"200": Schema(type="object", properties={"popularity": Schema(type="integer")})}
    request = Request(
        request_id="r", op_id="get-album", method="GET", url="https://api.test/albums/1",
        headers={}, query_params={}, body=None, auth_context=None, generation_strategy="grammar",
    )
    bugs = _run(agent.evaluate(request, _resp(200, {"popularity": "oops"}), op))
    assert len(bugs) == 1
    assert bugs[0].severity == BugSeverity.MEDIUM
    assert bugs[0].confirmation_tier == ConfirmationTier.CONFIRMED


# -- dependency: rate-limit-sensitive operation detection --------------------


def test_is_rate_limit_sensitive_op_matches_auth_otp_reset():
    assert is_rate_limit_sensitive_op(_op("login", "POST", "/auth/login"))
    assert is_rate_limit_sensitive_op(_op("check-otp", "POST", "/auth/v2/check-otp"))
    assert is_rate_limit_sensitive_op(_op("reset", "POST", "/users/password/reset"))
    assert not is_rate_limit_sensitive_op(_op("get-album", "GET", "/albums/{id}"))


# -- orchestrator: mass-assignment follow-up verification ---------------------


class _FakeExecutorSeq2:
    def __init__(self, responses):
        self._responses = list(responses)
        self.abort_reason = None

    async def send(self, request):
        return self._responses.pop(0)


def test_mass_assignment_followup_confirms_silent_privilege_escalation():
    create_op = _op("register-user", "POST", "/users")
    read_op = _op("get-user", "GET", "/users/{id}", [_path_param("id")])
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=[create_op, read_op], base_url="https://api.test")
    state.graph_state.budget_remaining = 100
    state.dependency_edges = [
        DependencyEdge(from_op="register-user", to_op="get-user", edge_type=EdgeType.CRUD, confidence=0.9, discovery_method="crud")
    ]
    store = ValueStore(identifier_names={"id"})
    store.record(create_op, {"id": "U1"})  # the just-created user's own id

    executor = _FakeExecutorSeq2([_resp(200, {"id": "U1", "isAdmin": True})])
    agents = {"executor": executor, "payload_gen": _FakePayloadGen(), "dependency": SimpleNamespace(neo4j=None)}
    ctx = _FlowCtx(state=state, agents=agents, valid_mode=True, control_probe=False, edge_index={}, known_pairs=set())
    ops_by_id = {create_op.op_id: create_op, read_op.op_id: read_op}

    request = Request(
        request_id="r", op_id="register-user", method="POST", url="https://api.test/users",
        headers={}, query_params={}, body={"name": "a", "isAdmin": True}, auth_context=None,
        generation_strategy="grammar",
    )
    # The write's own response does NOT echo isAdmin -- the case the existing
    # check_mass_assignment() detector cannot see.
    write_response = _resp(201, {"id": "U1", "name": "a"})

    _run(_maybe_verify_mass_assignment_followup(ctx, agents, create_op, request, write_response, store, ops_by_id))

    assert len(state.bugs_found) == 1
    bug = state.bugs_found[0]
    assert bug.type == "mass_assignment" and bug.confirmation_tier == ConfirmationTier.CONFIRMED
    assert bug.evidence["field"] == "isAdmin"


def test_mass_assignment_followup_no_finding_when_field_not_applied():
    create_op = _op("register-user", "POST", "/users")
    read_op = _op("get-user", "GET", "/users/{id}", [_path_param("id")])
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=[create_op, read_op], base_url="https://api.test")
    state.graph_state.budget_remaining = 100
    state.dependency_edges = [
        DependencyEdge(from_op="register-user", to_op="get-user", edge_type=EdgeType.CRUD, confidence=0.9, discovery_method="crud")
    ]
    store = ValueStore(identifier_names={"id"})
    store.record(create_op, {"id": "U1"})

    executor = _FakeExecutorSeq2([_resp(200, {"id": "U1"})])  # isAdmin correctly dropped
    agents = {"executor": executor, "payload_gen": _FakePayloadGen(), "dependency": SimpleNamespace(neo4j=None)}
    ctx = _FlowCtx(state=state, agents=agents, valid_mode=True, control_probe=False, edge_index={}, known_pairs=set())
    ops_by_id = {create_op.op_id: create_op, read_op.op_id: read_op}

    request = Request(
        request_id="r", op_id="register-user", method="POST", url="https://api.test/users",
        headers={}, query_params={}, body={"name": "a", "isAdmin": True}, auth_context=None,
        generation_strategy="grammar",
    )
    write_response = _resp(201, {"id": "U1", "name": "a"})

    _run(_maybe_verify_mass_assignment_followup(ctx, agents, create_op, request, write_response, store, ops_by_id))

    assert state.bugs_found == []


# -- orchestrator: rate-limit verification (opt-in) ----------------------------


def test_rate_limit_verification_reports_when_burst_never_throttled():
    op = _op("login", "POST", "/auth/login")
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=[op], base_url="https://api.test")
    state.graph_state.budget_remaining = 100
    store = ValueStore()
    executor = _FakeExecutorSeq2([_resp(200) for _ in range(15)])
    agents = {"executor": executor, "payload_gen": _FakePayloadGen(), "dependency": SimpleNamespace(neo4j=None)}
    ctx = _FlowCtx(state=state, agents=agents, valid_mode=True, control_probe=False, edge_index={}, known_pairs=set())

    found = _run(_run_rate_limit_verification(ctx, agents, store, max_ops=3, burst_size=15))

    assert found == 1
    assert state.requests_sent == 15
    assert state.bugs_found[0].type == "missing_rate_limiting"


def test_rate_limit_verification_no_finding_when_throttled():
    op = _op("login", "POST", "/auth/login")
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=[op], base_url="https://api.test")
    state.graph_state.budget_remaining = 100
    store = ValueStore()
    executor = _FakeExecutorSeq2([_resp(200)] * 5 + [_resp(429)])
    agents = {"executor": executor, "payload_gen": _FakePayloadGen(), "dependency": SimpleNamespace(neo4j=None)}
    ctx = _FlowCtx(state=state, agents=agents, valid_mode=True, control_probe=False, edge_index={}, known_pairs=set())

    found = _run(_run_rate_limit_verification(ctx, agents, store, max_ops=3, burst_size=15))

    assert found == 0
    assert state.bugs_found == []
    assert state.requests_sent == 6  # stopped as soon as a 429 was seen


def test_rate_limit_verification_skips_non_sensitive_operations():
    op = _op("get-album", "GET", "/albums/{id}", [_path_param("id")])
    state = FuzzerState()
    state.ir = SimpleNamespace(operations=[op], base_url="https://api.test")
    state.graph_state.budget_remaining = 100
    store = ValueStore()
    executor = _FakeExecutorSeq2([])
    agents = {"executor": executor, "payload_gen": _FakePayloadGen(), "dependency": SimpleNamespace(neo4j=None)}
    ctx = _FlowCtx(state=state, agents=agents, valid_mode=True, control_probe=False, edge_index={}, known_pairs=set())

    found = _run(_run_rate_limit_verification(ctx, agents, store, max_ops=3, burst_size=15))

    assert found == 0 and state.requests_sent == 0
