"""Core Pydantic v2 data models shared across every agent in the Fuzzer pipeline.

This module is the single source of truth for data contracts. Agents must not
redefine or subclass these models; they import directly from here per the
Agent Interface Contract (Section 5.2 of the spec: "Agents may import from
knowledge/, llm/, models.py, and config.py").
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# 4.1 Enums
# ---------------------------------------------------------------------------


class ParamLocation(str, Enum):
    """Where a parameter is carried on the wire."""

    QUERY = "query"
    PATH = "path"
    HEADER = "header"
    COOKIE = "cookie"
    BODY = "body"


class EdgeType(str, Enum):
    """Discovery method that produced a DependencyEdge.

    The first five members are all zero-request, spec-derived methods (the
    OAS/Swagger document alone is enough to propose them). RUNTIME_CONFIRMED
    means one of those spec-derived candidates was subsequently verified by
    an actual live response. RUNTIME_DISCOVERED is different: it has no
    static-analysis precedent at all -- no matching field names, no
    semantic equivalence, no path nesting, no shared examples -- and was
    found purely by observing that a live response from one operation
    contains a value later successfully reused by another operation. This
    is the "found a dependency the spec never mentioned" signal.
    """

    CRUD = "crud"
    CONSTRAINT = "constraint"
    STATIC_SCHEMA = "static_schema"
    SEMANTIC = "semantic"
    LLM_INFERRED = "llm_inferred"
    PATH_HIERARCHY = "path_hierarchy"
    # From ScanREST (Thilagam et al.): control-flow edges inferred from
    # keyword/security-requirement heuristics, not parameter matching.
    # AUTHENTICATION: an auth operation (login/token) -> any operation whose
    # spec declares a security requirement. WORKFLOW: a signup-like
    # operation -> a login-like operation. Both are always 100% confident
    # ordering constraints, not probabilistic data-flow guesses.
    AUTHENTICATION = "authentication"
    WORKFLOW = "workflow"
    EXAMPLE_MINED = "example_mined"
    RUNTIME_CONFIRMED = "runtime_confirmed"
    RUNTIME_DISCOVERED = "runtime_discovered"


class BugSeverity(str, Enum):
    """Severity classification assigned by the Oracle agent."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_SEVERITY_ORDER = {
    BugSeverity.INFO: 0,
    BugSeverity.LOW: 1,
    BugSeverity.MEDIUM: 2,
    BugSeverity.HIGH: 3,
    BugSeverity.CRITICAL: 4,
}


def severity_at_least(severity: "BugSeverity", minimum: "BugSeverity") -> bool:
    """Check whether a severity meets or exceeds a minimum threshold.

    Args:
        severity: The severity to check.
        minimum: The minimum severity required.

    Returns:
        True if severity >= minimum in the fixed info < low < medium < high
        < critical ordering.
    """
    return _SEVERITY_ORDER[severity] >= _SEVERITY_ORDER[minimum]


class ConfirmationTier(str, Enum):
    """How much evidence backs a Bug finding.

    Deliberately three tiers, from strongest to weakest evidence:

    - CONFIRMED: a deterministic detector's signal that has additionally
        been verified to reproduce on replay (see orchestrator's
        replay-verification step), OR a mechanism (like idempotency) whose
        very detection already required two independent live observations
        to agree, making a further replay redundant.
    - STRONG_CANDIDATE: either a deterministic detector's signal not yet
        replay-verified (e.g. budget ran out, or the method isn't safe to
        auto-replay), or an LLM (semantic_anomaly) finding that is
        corroborated by at least one deterministic detector firing on the
        same response.
    - HEURISTIC_OBSERVATION: an LLM finding with no corroborating
        deterministic signal. Excluded from headline "bugs found" counts
        by default, since this is exactly the tier that produces
        hallucinated findings (e.g. flagging an ordinary "timestamp"
        field as a "schema mismatch").
    """

    CONFIRMED = "confirmed"
    STRONG_CANDIDATE = "strong_candidate"
    HEURISTIC_OBSERVATION = "heuristic_observation"


class AuthScheme(str, Enum):
    """Authentication schemes supported by the Auth agent."""

    NONE = "none"
    API_KEY = "api_key"
    BASIC = "basic"
    BEARER = "bearer"
    JWT = "jwt"
    OAUTH2_CLIENT_CREDENTIALS = "oauth2_client_credentials"
    OAUTH2_PASSWORD = "oauth2_password"
    OAUTH2_AUTH_CODE_PKCE = "oauth2_auth_code_pkce"
    MTLS = "mtls"


# ---------------------------------------------------------------------------
# 4.2 Schema, Parameter, Operation, IR
# ---------------------------------------------------------------------------


class Schema(BaseModel):
    """Recursive representation of an OpenAPI schema object.

    Attributes:
        name: Optional schema component name (e.g. from #/components/schemas).
        type: JSON Schema primitive type (string, integer, object, array, ...).
        properties: Nested field name -> Schema mapping for object types.
        required_fields: Names of properties that are required on this schema.
        items: Schema of array elements, when type == "array".
        enum: Enumerated allowed values, if the schema restricts to a set.
        format: OpenAPI format hint (e.g. "int64", "uuid", "date-time").
        example: A representative example value pulled from the spec.
    """

    model_config = ConfigDict(populate_by_name=True)

    name: Optional[str] = None
    type: str
    properties: dict[str, "Schema"] = Field(default_factory=dict)
    required_fields: list[str] = Field(default_factory=list)
    items: Optional["Schema"] = None
    enum: Optional[list] = None
    format: Optional[str] = None
    example: Any = None


class Parameter(BaseModel):
    """A single request parameter (query, path, header, cookie, or body).

    Attributes:
        name: Wire name of the parameter.
        location: Where the parameter travels (see ParamLocation).
        schema_: The value schema for this parameter (aliased "schema" in
            source specs, per OpenAPI convention).
        required: Whether the operation fails validation without this param.
        description: Human-readable description carried from the spec.
        examples: Any example values found in the spec.
        semantic_class: Populated by the Semantic agent once two or more
            parameters across operations are judged to refer to the same
            underlying concept (e.g. "user_identifier" and "userId").
    """

    model_config = ConfigDict(populate_by_name=True)

    name: str
    location: ParamLocation
    schema_: Schema = Field(alias="schema")
    required: bool = False
    description: Optional[str] = None
    examples: list = Field(default_factory=list)
    semantic_class: Optional[str] = None


class Operation(BaseModel):
    """A single API operation (one HTTP method + path combination).

    Attributes:
        op_id: Stable, unique identifier for this operation across the run.
        method: HTTP method in upper case (GET, POST, PUT, DELETE, PATCH...).
        path: Raw path template, including {placeholders}.
        service: Name of the owning service (supports multi-service IRs).
        tags: OpenAPI tags associated with this operation.
        parameters: All query/path/header/cookie parameters.
        request_body: Schema of the request body, if any.
        responses: Status code string -> Schema mapping of response bodies.
        security: Raw security requirement objects copied from the spec.
        description: Human-readable operation description.
        deprecated: Whether the spec marks this operation deprecated.
    """

    op_id: str
    method: str
    path: str
    service: str
    tags: list[str] = Field(default_factory=list)
    parameters: list[Parameter] = Field(default_factory=list)
    request_body: Optional[Schema] = None
    responses: dict[str, Schema] = Field(default_factory=dict)
    security: list[dict] = Field(default_factory=list)
    description: Optional[str] = None
    deprecated: bool = False


class IR(BaseModel):
    """Intermediate representation of a fully parsed API specification.

    Attributes:
        service_name: Human-friendly name of the target service.
        base_url: Root URL that all operation paths are relative to.
        version: API version string reported by the spec.
        operations: Every operation discovered in the spec.
        security_schemes: Raw securitySchemes block from the spec, keyed by
            scheme name.
    """

    service_name: str
    base_url: str
    version: str
    operations: list[Operation]
    security_schemes: dict[str, dict] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 4.5 AuthContext (defined ahead of Request, which references it)
# ---------------------------------------------------------------------------


class AuthContext(BaseModel):
    """Holds the currently active credential material for the target API.

    Attributes:
        scheme: Which AuthScheme is in effect.
        token: Bearer/JWT/API-key token value, if applicable.
        refresh_token: OAuth2 refresh token, if applicable.
        expires_at: When the current token expires, if known.
        scopes: OAuth2 scopes granted to the current token.
        persona_id: Identifier of the logical test persona this context
            belongs to (supports multi-user / privilege-escalation testing).
    """

    scheme: AuthScheme
    token: Optional[str] = None
    refresh_token: Optional[str] = None
    expires_at: Optional[datetime] = None
    scopes: list[str] = Field(default_factory=list)
    persona_id: Optional[str] = None


# ---------------------------------------------------------------------------
# 4.3 Request and Response
# ---------------------------------------------------------------------------


class Request(BaseModel):
    """A single concrete HTTP request the Executor agent will send.

    Attributes:
        request_id: Unique identifier for this request instance.
        op_id: The Operation this request instantiates.
        method: HTTP method actually used.
        url: Fully resolved URL (path params substituted).
        headers: Header map, including trace-injection headers if enabled.
        query_params: Resolved query parameter values.
        body: Resolved request body payload, if any.
        auth_context: The AuthContext used to authorize this request.
        generation_strategy: Which PayloadGenAgent strategy produced this
            request's values (grammar, boundary, adversarial, mutation,
            llm_guided, or "artifact_propagation" for requests built by
            ReconAgent's layered-discovery propagation). None for requests
            not built by PayloadGenAgent (e.g. hand-constructed test
            fixtures). Lets OracleAgent flag e.g. an adversarial-strategy
            request that unexpectedly got a 2xx as unexpected-input
            acceptance.
    """

    request_id: str
    op_id: str
    method: str
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    query_params: dict[str, Any] = Field(default_factory=dict)
    body: Optional[Any] = None
    auth_context: Optional[AuthContext] = None
    generation_strategy: Optional[str] = None


class Response(BaseModel):
    """The observed result of sending a Request.

    Attributes:
        request_id: Matches the originating Request.request_id.
        op_id: Matches the originating Request.op_id.
        status_code: HTTP status code returned.
        headers: Response headers.
        body: Parsed response body (dict/list/str/None).
        latency_ms: Wall-clock time taken to receive the response.
        timestamp: When the response was received.
    """

    request_id: str
    op_id: str
    status_code: int
    headers: dict[str, str]
    body: Any
    latency_ms: float
    timestamp: datetime


class RequestLogEntry(BaseModel):
    """One sent-request / received-response pair, kept for the full-traffic
    log written alongside the HTML/SARIF reports.

    This is deliberately a FLAT record (not just "a Request plus a
    Response") so the written-out log is self-contained and directly
    readable/greppable without cross-referencing two lists by request_id,
    and so the endpoint actually hit is a first-class field rather than
    something you have to reconstruct from `request.url` every time.

    Attributes:
        sequence: 1-based order this request was sent in, for this run.
        timestamp: When the response was received (or when the attempt
            failed, if no response came back).
        method: HTTP method sent.
        endpoint: The fully-resolved URL that was actually hit (path
            params substituted) -- "to which endpoint the request was
            sent", as asked for.
        op_id: The Operation this request instantiates, for cross-
            referencing against the dependency graph / findings.
        generation_strategy: Which pass/strategy produced this request
            (e.g. "grammar", "bola_probe", "jwt_forgery", "mass_assignment_
            active_verification", "state_verification", ...) -- lets you
            filter the log down to "just the requests round 3's new pass
            sent", for example.
        request_headers: Headers as sent, with any Authorization/token-
            bearing header value replaced by a fixed redaction marker (see
            `redact_auth_header` below) -- the log is meant to be safe to
            attach to a bug report or share with a teammate without also
            handing them a live session token.
        request_query_params: Query parameters as sent.
        request_body: Request body as sent (unredacted -- a privileged
            field planted on purpose, e.g. by the mass-assignment pass, is
            exactly what you want visible here).
        response_status: HTTP status code received, or None if the
            request could not be sent/no response came back at all (see
            `send_error`).
        response_headers: Response headers, or {} if there was no response.
        response_body: Parsed response body, or None if there was no
            response.
        latency_ms: Response latency, or None if there was no response.
        send_error: If the request could not be sent or errored out
            (`_safe_send` returning None), a short description of why.
            None on a normal send/response, however the response's own
            status code came out.
    """

    sequence: int
    timestamp: datetime
    method: str
    endpoint: str
    op_id: str
    generation_strategy: Optional[str] = None
    request_headers: dict[str, str] = Field(default_factory=dict)
    request_query_params: dict[str, Any] = Field(default_factory=dict)
    request_body: Optional[Any] = None
    response_status: Optional[int] = None
    response_headers: dict[str, str] = Field(default_factory=dict)
    response_body: Any = None
    latency_ms: Optional[float] = None
    send_error: Optional[str] = None


# ---------------------------------------------------------------------------
# 4.4 DependencyEdge and GraphState
# ---------------------------------------------------------------------------


class DependencyEdge(BaseModel):
    """A candidate or confirmed producer -> consumer dependency.

    Belief in this edge is tracked as a Beta-Bernoulli distribution
    (alpha, beta) rather than a single scalar: `confidence` remains the
    point-estimate view (alpha / (alpha + beta)) for backward
    compatibility with existing display/serialization code, but the real
    state lives in alpha/beta, which distinguishes "confident because we
    have many consistent observations" from "confident because a single
    strong-prior static match said so" -- two edges can show the same
    confidence while having very different amounts of actual evidence
    behind them, which the scalar alone can't express.

    Attributes:
        from_op: op_id of the producing operation.
        to_op: op_id of the consuming operation.
        edge_type: Discovery method (see EdgeType).
        confidence: Probability in [0, 1] that this dependency is real.
            Derived as alpha / (alpha + beta); use beta_confidence() to
            recompute this after mutating alpha/beta directly.
        alpha: Beta distribution's alpha (pseudo-count of "success"
            observations, including the seeded static-analysis prior).
        beta: Beta distribution's beta (pseudo-count of "failure"
            observations).
        evidence: Free-form evidence supporting this edge (field names,
            matched values, LLM reasoning, etc.).
        discovery_method: Human-readable label of which algorithm produced
            this edge (may be more specific than edge_type, e.g.
            "static_schema+llm_inference" after a noisy-OR merge).
        traversal_count: Number of times this edge has been exercised at
            runtime.
    """

    from_op: str
    to_op: str
    edge_type: EdgeType
    confidence: float
    alpha: float = 1.0
    beta: float = 1.0
    evidence: dict = Field(default_factory=dict)
    discovery_method: str = ""
    traversal_count: int = 0


# Total pseudo-observations a seeded static-analysis prior is worth. A
# confidence of 0.9 becomes alpha=9, beta=1 with the default strength of
# 10 -- strong enough to reflect real signal, but still just one runtime
# observation away from being meaningfully updated (unlike confidence=1.0,
# which would otherwise take many contradicting observations to move).
_DEFAULT_PRIOR_STRENGTH = 10.0


def beta_seed_prior(confidence: float, prior_strength: float = _DEFAULT_PRIOR_STRENGTH) -> tuple[float, float]:
    """Convert a static-analysis scalar confidence into a Beta prior.

    Args:
        confidence: A confidence value in [0, 1], e.g. from a noisy-OR
            merge of static discovery methods.
        prior_strength: How many pseudo-observations this prior is worth.
            Higher means the static signal takes more runtime evidence to
            move away from.

    Returns:
        An (alpha, beta) pair, each floored at 0.5 so neither ever reaches
        exactly zero (which would make the distribution degenerate).
    """
    confidence = min(max(confidence, 0.0), 1.0)
    alpha = max(confidence * prior_strength, 0.5)
    beta = max((1.0 - confidence) * prior_strength, 0.5)
    return alpha, beta


def beta_update(alpha: float, beta: float, success: bool) -> tuple[float, float]:
    """Apply one Bernoulli observation to a Beta belief.

    Args:
        alpha: Current alpha.
        beta: Current beta.
        success: True if this observation supports the edge being real
            (e.g. an artifact was accepted), False if it counts against it
            (e.g. a propagation probe was rejected).

    Returns:
        The updated (alpha, beta) pair.
    """
    if success:
        return alpha + 1.0, beta
    return alpha, beta + 1.0


def beta_confidence(alpha: float, beta: float) -> float:
    """Compute the point-estimate confidence of a Beta belief.

    Args:
        alpha: Current alpha.
        beta: Current beta.

    Returns:
        alpha / (alpha + beta), or 0.5 if both are zero (should not
        normally happen given beta_seed_prior's floor, but handled
        defensively).
    """
    total = alpha + beta
    if total <= 0:
        return 0.5
    return alpha / total


def beta_uncertainty(alpha: float, beta: float) -> float:
    """Compute an uncertainty score for a Beta belief.

    Args:
        alpha: Current alpha.
        beta: Current beta.

    Returns:
        The Beta distribution's variance: alpha*beta / ((alpha+beta)^2 *
        (alpha+beta+1)). This shrinks as alpha+beta grows (more
        observations = more certainty) even if the point-estimate
        confidence stays the same -- e.g. Beta(9,1) and Beta(90,10) both
        have confidence 0.9, but the latter has far lower variance,
        correctly reflecting that it rests on much more evidence. Used in
        place of a bare `1 - confidence` term for information-gain-driven
        scheduling, since that naive form can't distinguish those two
        cases.
    """
    total = alpha + beta
    if total <= 0:
        return 0.25  # max possible variance, at alpha=beta
    return (alpha * beta) / (total * total * (total + 1.0))


class GraphState(BaseModel):
    """A point-in-time summary snapshot of the dependency graph.

    Attributes:
        num_nodes: Number of distinct operations represented in the graph.
        num_edges: Total number of edges (across all types).
        edges_by_type: Per-EdgeType edge counts.
        coverage_pct: Deprecated alias for success_coverage_pct, kept for
            backward compatibility with earlier reports/dashboards. New
            code should read the more specific fields below instead, since
            "coverage" alone is ambiguous between "we tried it" and "it
            worked."
        attempted_coverage_pct: Percentage of operations that have
            received at least one request, regardless of outcome. Nearly
            always reaches 100% once the request budget covers the
            operation count -- this measures probing breadth, not success.
        success_coverage_pct: Percentage of operations that have been
            successfully exercised at least once (2xx response observed).
            This is what earlier versions called `coverage_pct`.
        status_diversity_score: Average number of distinct HTTP status
            codes observed per attempted operation. A cheap black-box
            surrogate for "have we actually explored this operation's
            behavior space" (an operation hit once and only ever
            returning 200 scores 1.0; one that's shown 200/400/404/500
            scores 4.0) -- not a percentage, since it's unbounded above.
        edge_verification_pct: Percentage of graph edges that have been
            runtime-verified (RUNTIME_CONFIRMED or RUNTIME_DISCOVERED),
            out of all edges in the graph (including still-unverified
            spec-derived candidates).
        chain_coverage_pct: Percentage of runtime-verified edges
            (RUNTIME_CONFIRMED or RUNTIME_DISCOVERED) where BOTH endpoint
            operations have themselves been successfully probed --
            approximates whether a full producer-to-consumer chain was
            actually exercised end to end, not just individually touched.
        budget_remaining: Number of HTTP requests still allowed under the
            configured max_probing_requests budget.
        unverified_edges: op-pair keys ("from_op->to_op") for edges whose
            confidence has not yet reached 1.0 (i.e. not RUNTIME_CONFIRMED).
    """

    num_nodes: int
    num_edges: int
    edges_by_type: dict[EdgeType, int]
    coverage_pct: float
    attempted_coverage_pct: float = 0.0
    success_coverage_pct: float = 0.0
    status_diversity_score: float = 0.0
    edge_verification_pct: float = 0.0
    chain_coverage_pct: float = 0.0
    budget_remaining: int
    unverified_edges: list[str]


# ---------------------------------------------------------------------------
# 4.5 Bug
# ---------------------------------------------------------------------------


class Bug(BaseModel):
    """A finding raised by the Oracle agent.

    Attributes:
        bug_id: Unique identifier for this finding.
        type: Bug category (schema_violation, idempotency, idor, ...).
        severity: BugSeverity classification.
        confidence: Probability in [0, 1] that this finding is a genuine
            issue rather than a false positive. Deterministic detectors
            (schema_violation, auth_bypass, info_disclosure pattern
            matches, etc.) default to 1.0 since they're exact rule
            matches; LLM-judged findings (semantic_anomaly) carry
            whatever confidence the model reported.
        confirmation_tier: How much evidence backs this finding -- see
            ConfirmationTier. Set initially by OracleAgent (deterministic
            detectors start at STRONG_CANDIDATE; LLM findings start at
            either STRONG_CANDIDATE or HEURISTIC_OBSERVATION depending on
            whether a deterministic detector also fired on the same
            response), and may be promoted to CONFIRMED afterward by the
            orchestrator's replay-verification step.
        operation: op_id where the bug was observed.
        request: The Request that triggered the finding.
        response: The Response that evidenced the finding.
        evidence: Free-form supporting evidence (e.g. LLM reasoning,
            schema-diff, stack trace snippet, matched info-disclosure
            pattern names).
        suggested_followups: Mutation strategies worth trying next given
            this finding (e.g. ["idor", "sqli"]), from the fixed set:
            idor, auth_bypass, sqli, xss, ssrf, path_traversal,
            jwt_manipulation, replay, boundary. Empty if nothing specific
            stood out.
        timestamp: When the finding was recorded.
        reproducible: Whether replaying the same Request was actually
            verified to reproduce the same Response characteristics.
            Distinct from confirmation_tier: idempotency findings reach
            CONFIRMED without this ever being set True (the detection
            mechanism itself already required two independent live
            observations to agree, so a further replay is redundant),
            whereas other deterministic findings only reach CONFIRMED
            once this is actually verified True.
    """

    bug_id: str
    type: str
    severity: BugSeverity
    confidence: float = 1.0
    confirmation_tier: ConfirmationTier = ConfirmationTier.STRONG_CANDIDATE
    operation: str
    request: Request
    response: Response
    evidence: dict = Field(default_factory=dict)
    suggested_followups: list[str] = Field(default_factory=list)
    timestamp: datetime
    reproducible: bool = False


class Artifact(BaseModel):
    """A reusable value extracted from a live Response by ReconAgent.

    Artifacts are the raw material for layered discovery: an id, token,
    cookie, URL, ETag, or pagination cursor produced by one operation may
    turn out to be exactly what another, seemingly-unrelated operation
    needs -- revealing a dependency the OAS spec never declared.

    Attributes:
        kind: Category of artifact -- one of "id", "token", "cookie",
            "url", "etag", "cursor", "email", "uuid".
        value: The extracted raw value.
        source_op: op_id of the operation whose response produced this
            artifact.
        field_name: The response field (or header name) the value was
            extracted from, dotted for nested fields (e.g.
            "category.id").
    """

    kind: str
    value: Any
    source_op: str
    field_name: str


# ---------------------------------------------------------------------------
# 4.6 FuzzerState (Orchestrator State)
# ---------------------------------------------------------------------------


def _default_graph_state() -> GraphState:
    return GraphState(
        num_nodes=0,
        num_edges=0,
        edges_by_type={},
        coverage_pct=0.0,
        budget_remaining=100,
        unverified_edges=[],
    )


class FuzzerState(BaseModel):
    """The single shared state object threaded through every agent.

    Per the Agent Interface Contract, agents communicate only through this
    object -- they must never import one another directly.

    Attributes:
        ir: The parsed intermediate representation of the target API, set
            by SpecParserAgent.
        graph_state: The latest dependency-graph summary.
        auth_context: The currently active credential context.
        requests_sent: Running count of HTTP requests issued by Executor.
        bugs_found: All Bug findings accumulated so far.
        equivalence_classes: semantic_class -> list of "op_id.param_name"
            strings that the Semantic agent judged equivalent.
        artifacts: Every reusable value ReconAgent has extracted so far
            from live responses, across the whole run. Grows monotonically;
            used both to feed layered-discovery propagation and as
            few-shot material for payload generation.
        known_edge_pairs: Every "from_op->to_op" pair already known to the
            dependency graph, from ANY discovery method and confidence
            level (not just unverified ones -- see GraphState.unverified_edges
            for that narrower list). Populated by DependencyAgent after
            Phase A, extended as ReconAgent confirms new edges during
            Phase C. Lets ReconAgent's novel-candidate discovery tell a
            genuinely undeclared dependency apart from one the spec
            already implied.
        edge_beliefs: Beta-Bernoulli belief state for Phase C's novel
            candidates, keyed by "from_op->to_op" -> {"alpha": ..., "beta":
            ...}. Unlike DependencyEdge (which only exists once an edge is
            confirmed), this retains evidence from REJECTED propagation
            probes too -- a novel candidate that failed still gets its
            beta incremented here, so that evidence isn't silently
            discarded the way it previously was.
        dependency_edges: The real, live DependencyEdge objects (each
            carrying genuine alpha/beta, not a placeholder) produced by
            DependencyAgent after Phase A and mutated in place as Phase B
            confirms edges via mine_response(). This is the single source
            of truth request-scheduling code should read real
            confidence/uncertainty from -- earlier code had to
            reconstruct ephemeral placeholder edges (flat 0.5 confidence)
            from graph_state.unverified_edges' bare "from->to" strings,
            since there was nowhere else to get the real belief state
            from without a live Neo4j round trip.
        last_response: The most recently received Response, if any.
        should_continue: Set to False by GraphReasonerAgent (or the budget
            check in the orchestrator) to signal the main loop should stop.
        request_log: Every request/response pair sent this run, in order,
            across every phase and pass (Phase B/C dependency probing,
            BOLA, SQLi, JWT, NoSQLi, BFLA, mass assignment, the edge-
            closure sweep, replay verification -- everywhere `_safe_send`
            or the replay path is used). Written out as its own file
            alongside the HTML/SARIF reports at the end of the run; kept
            on `state` itself (rather than, say, a module-level list) so
            it's visible to anything else that inspects FuzzerState, and
            round-trips correctly through LangGraph's own state passing
            the same way every other field here does.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    ir: Optional[IR] = None
    graph_state: GraphState = Field(default_factory=_default_graph_state)
    auth_context: Optional[AuthContext] = None
    requests_sent: int = 0
    bugs_found: list[Bug] = Field(default_factory=list)
    equivalence_classes: dict[str, list[str]] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    known_edge_pairs: list[str] = Field(default_factory=list)
    edge_beliefs: dict[str, dict[str, float]] = Field(default_factory=dict)
    dependency_edges: list["DependencyEdge"] = Field(default_factory=list)
    last_response: Optional[Response] = None
    should_continue: bool = True
    request_log: list["RequestLogEntry"] = Field(default_factory=list)


# Resolve forward references introduced by the recursive Schema model and by
# Request's forward reference to AuthContext (declared after Request in the
# spec's Section 4.3, but defined above here for import-order safety).
Schema.model_rebuild()
Parameter.model_rebuild()
Operation.model_rebuild()
IR.model_rebuild()
Request.model_rebuild()
Response.model_rebuild()
DependencyEdge.model_rebuild()
GraphState.model_rebuild()
Bug.model_rebuild()
AuthContext.model_rebuild()
Artifact.model_rebuild()
FuzzerState.model_rebuild()