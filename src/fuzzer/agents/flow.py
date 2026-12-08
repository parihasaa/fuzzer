"""Value-flow tracking: remembers real identifiers returned by earlier
responses and decides which of them to feed into later requests.

Why this exists
---------------
The original pipeline generated every request parameter independently
(grammar / LLM / mutation / boundary / adversarial), so a value returned by
operation A was never actually *used* when calling operation B. That made
genuine dependency confirmation impossible: the only evidence available was
"some earlier value also appears in this response", which is trivially true
for the producer's own response.

This module closes that loop. After a producer returns 2xx, its id-like
values are recorded here. When a consumer needs an id-like parameter, the
store proposes the best-matching producer value (using known graph edges,
name similarity, and resource nouns such as a ``type`` sibling field). The
orchestrator then sends the request and credits or refutes the producer ->
consumer edge based on what the server actually does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from fuzzer.agents.recon import _classify_scalar
from fuzzer.models import DependencyEdge, EdgeType, Operation, ParamLocation

# Field names that merely wrap a list/page and carry no resource meaning.
_GENERIC_KEYS = {"items", "data", "results", "content", "entries", "records", "list"}

# Trailing path segments that name an action rather than a resource, e.g.
# ``GET /me/tracks/contains?ids=...`` is still about tracks.
_ACTION_SEGMENTS = {"contains", "check", "batch", "bulk"}

# API-version path segments ("v1", "v2") name no resource at all -- without
# skipping these, "/users/v1/{username}" would pick "v1", not "users", as
# the resource immediately preceding the placeholder.
_VERSION_SEGMENT_RE = re.compile(r"(?i)^v\d+$")

# Artifact kinds worth feeding into other requests as identifiers.
_FLOW_KINDS = {"id", "uuid"}

VERIFIED_EDGE_TYPES = (EdgeType.RUNTIME_CONFIRMED, EdgeType.RUNTIME_DISCOVERED)


def singular(noun: str) -> str:
    """Crude English singularization, good enough for resource nouns.

    Args:
        noun: A resource noun such as "albums" or "playlist".

    Returns:
        The lowercase singular form ("album", "playlist").
    """
    noun = noun.strip().lower().replace("-", "_")
    if noun.endswith("ies") and len(noun) > 4:
        return noun[:-3] + "y"
    if noun.endswith("ses") and len(noun) > 4:
        return noun[:-2]
    if noun.endswith("s") and not noun.endswith("ss") and len(noun) > 2:
        return noun[:-1]
    return noun


def _path_nouns(path: str) -> set[str]:
    """Singular nouns for every literal (non-{param}) segment of a path."""
    nouns: set[str] = set()
    for segment in path.split("/"):
        if not segment or segment.startswith("{"):
            continue
        for piece in re.split(r"[-_]", segment):
            if piece:
                nouns.add(singular(piece))
        nouns.add(singular(segment))
    return nouns


def is_plural_id_name(name: str) -> bool:
    """True for parameter names like ``ids`` / ``album_ids`` / ``albumIds``."""
    low = name.lower()
    return low == "ids" or low.endswith("_ids") or name.endswith("Ids")


def param_noun(op: Operation, name: str) -> Optional[str]:
    """Work out which resource an id-like parameter refers to.

    Args:
        op: The consuming Operation.
        name: The parameter (or body field) name.

    Returns:
        A singular resource noun ("album", "playlist", "user"), or None if
        the name does not look like an identifier at all.

        For bare ``id`` / ``ids`` the noun comes from the path segment that
        precedes the placeholder (``/albums/{id}`` -> "album") or, for a
        query ``ids`` list, the last literal path segment.
    """
    low = name.lower()
    base: Optional[str] = None
    segments = [s for s in op.path.split("/") if s]
    placeholder = "{" + name + "}"
    if placeholder in segments:
        # ANY path placeholder is an identifier for whatever resource the
        # path segment before it names -- "/users/v1/{username}" -> "user",
        # not just the "/{id}" convention. This is what lets the fuzzer
        # chain requests on APIs that key resources by a natural name
        # (username, slug, book_title) instead of a generic id/uuid.
        idx = segments.index(placeholder)
        literal = [
            s
            for s in segments[:idx]
            if not s.startswith("{") and s.lower() not in _ACTION_SEGMENTS and not _VERSION_SEGMENT_RE.match(s)
        ]
        base = literal[-1] if literal else None
    elif low in ("id", "ids"):
        literal = [
            s
            for s in segments
            if not s.startswith("{") and s.lower() not in _ACTION_SEGMENTS and not _VERSION_SEGMENT_RE.match(s)
        ]
        base = literal[-1] if literal else None
    elif low.endswith("_ids"):
        base = low[:-4]
    elif low.endswith("_id"):
        base = low[:-3]
    elif name.endswith("Ids") and len(name) > 3:
        base = name[:-3]
    elif name.endswith("Id") and len(name) > 2:
        base = name[:-2]
    if not base:
        return None
    return singular(re.sub(r"(?<!^)(?=[A-Z])", "_", base).lower())


@dataclass
class FlowGroup:
    """All remembered values of one id-like field from one producer.

    Attributes:
        op_id: The producing operation.
        leaf: The field's leaf name (e.g. "id").
        kind: Artifact kind ("id" or "uuid").
        specific: Singular resource nouns taken from the response itself
            (a sibling ``type`` field or the enclosing key). Authoritative
            when present.
        path_tags: Singular nouns from the producer's path; only used when
            the response gave no specific hint.
        values: Distinct values, newest first.
    """

    op_id: str
    leaf: str
    kind: str
    specific: set[str] = field(default_factory=set)
    path_tags: set[str] = field(default_factory=set)
    values: list[Any] = field(default_factory=list)

    def matches_noun(self, noun: str) -> bool:
        """Whether these ids plausibly identify the given resource noun."""
        return noun in (self.specific or self.path_tags)

    @property
    def key(self) -> str:
        return f"{self.op_id}|{self.leaf}"


@dataclass
class FlowUse:
    """One real value injected into a request, for later credit/blame.

    Attributes:
        param: Parameter or body-field name that received the value.
        group: The FlowGroup the value was drawn from.
        values: The concrete value(s) used (several for plural id lists).
        in_body: True if the target was a request-body field.
    """

    param: str
    group: FlowGroup
    values: list[Any]
    in_body: bool = False

    @property
    def value(self) -> Any:
        return self.values[0]


def collect_identifier_field_names(ir: Any) -> set[str]:
    """Every required path-parameter name used anywhere in the spec.

    Driving "what counts as an identifier field" from the spec's own path
    parameters (rather than a fixed id/uuid keyword list) is what lets
    ValueStore recognise a natural-key response field it would otherwise
    ignore -- a "username" field in a GET /users/v1 list response, on an
    API whose resources are addressed as /users/v1/{username} rather than
    by a generic {id}. If the spec uses a name as a path parameter, that
    name IS an identifier on this API, whatever it's called.

    Args:
        ir: The parsed Intermediate Representation.

    Returns:
        Lowercased parameter names (e.g. {"id", "username", "book_title"}).
    """
    names: set[str] = set()
    for op in ir.operations:
        for param in op.parameters:
            if param.location == ParamLocation.PATH:
                names.add(param.name.lower())
    return names


class ValueStore:
    """Remembers id-like values from successful responses.

    Attributes:
        max_values_per_group: Cap on remembered values per (op, field).
    """

    def __init__(
        self, max_values_per_group: int = 25, identifier_names: Optional[set[str]] = None
    ) -> None:
        self.max_values_per_group = max_values_per_group
        # See collect_identifier_field_names(): response fields matching one
        # of these names are captured even when recon.py's generic id/uuid
        # heuristic wouldn't recognise them.
        self._identifier_names: set[str] = identifier_names or set()
        self._groups: dict[tuple[str, str, frozenset[str]], FlowGroup] = {}

    def __len__(self) -> int:
        return sum(len(g.values) for g in self._groups.values())

    def record(self, op: Operation, body: Any) -> int:
        """Record every id-like value found in a 2xx response body.

        Args:
            op: The Operation that produced the response.
            body: The parsed response body.

        Returns:
            How many new values were stored.
        """
        if body is None:
            return 0
        path_tags = _path_nouns(op.path)
        added = 0

        def _walk(node: Any, ctx_key: Optional[str]) -> None:
            nonlocal added
            if isinstance(node, dict):
                type_tag = node.get("type") if isinstance(node.get("type"), str) else None
                for key, value in node.items():
                    if isinstance(value, (dict, list)):
                        next_ctx = ctx_key if str(key).lower() in _GENERIC_KEYS else str(key)
                        _walk(value, next_ctx)
                        continue
                    kind = _classify_scalar(str(key), value)
                    if kind not in _FLOW_KINDS:
                        if (
                            str(key).lower() in self._identifier_names
                            and isinstance(value, (str, int))
                            and not isinstance(value, bool)
                        ):
                            kind = "id"
                        else:
                            continue
                    specific: set[str] = set()
                    if type_tag:
                        specific.add(singular(type_tag))
                    elif ctx_key:
                        specific.add(singular(ctx_key))
                    if self._add(op.op_id, str(key), kind, specific, path_tags, value):
                        added += 1
            elif isinstance(node, list):
                for item in node:
                    _walk(item, ctx_key)

        _walk(body, None)
        return added

    def _add(
        self,
        op_id: str,
        leaf: str,
        kind: str,
        specific: set[str],
        path_tags: set[str],
        value: Any,
    ) -> bool:
        # Groups are split by their response-derived resource nouns so one
        # response that mixes e.g. albums and artists never blends their ids.
        key = (op_id, leaf, frozenset(specific))
        group = self._groups.get(key)
        if group is None:
            group = FlowGroup(
                op_id=op_id, leaf=leaf, kind=kind, specific=set(specific), path_tags=set(path_tags)
            )
            self._groups[key] = group
        if value in group.values:
            return False
        group.values.insert(0, value)
        del group.values[self.max_values_per_group :]
        return True

    def groups_for(self, op_id: str) -> list[FlowGroup]:
        """All groups produced by one operation."""
        return [g for (o, _, _), g in self._groups.items() if o == op_id]

    def candidates(
        self,
        op: Operation,
        name: str,
        edge_index: dict[tuple[str, str], DependencyEdge],
        refuted: set[tuple[str, str, str]],
        tried: set[str],
        min_score: float = 2.0,
    ) -> list[tuple[float, FlowGroup]]:
        """Rank stored value groups that could satisfy one parameter.

        Args:
            op: The consuming Operation.
            name: Parameter (or body-field) name to fill.
            edge_index: (from_op, to_op) -> DependencyEdge for every known
                edge; an existing edge naming this parameter is strong
                evidence.
            refuted: (consumer_op, param, producer_op) triples already
                seen to fail with a client error.
            tried: FlowGroup.key values already attempted for this
                (consumer_op, param).
            min_score: Minimum score to be considered a candidate.

        Returns:
            (score, group) pairs, best first, excluding the consumer's own
            values, refuted producers, and already-tried groups.
        """
        from fuzzer.agents.dependency import normalized_name_similarity  # lazy: avoid a circular top-level import

        noun = param_noun(op, name)
        if noun is None:
            return []
        scored: list[tuple[float, FlowGroup]] = []
        for (producer_op, leaf, _), group in self._groups.items():
            if producer_op == op.op_id or not group.values:
                continue
            if (op.op_id, name, producer_op) in refuted or group.key in tried:
                continue
            score = 0.0
            edge = edge_index.get((producer_op, op.op_id))
            if edge is not None and edge.evidence.get("param") == name and edge.evidence.get("field") == leaf:
                score += 3.0
            noun_match = group.matches_noun(noun)
            if noun_match:
                score += 3.0
            if leaf.lower() != "id" and normalized_name_similarity(leaf, name) >= 0.8:
                score += 2.0
            elif leaf.lower() == "id" and noun_match:
                score += 1.0
            if score >= min_score:
                scored.append((score, group))
        scored.sort(key=lambda pair: -pair[0])
        return scored


def edge_mapping(edge: DependencyEdge) -> Optional[tuple[str, str]]:
    """(param, field) pair an edge claims, when its evidence names one."""
    param = edge.evidence.get("param")
    leaf = edge.evidence.get("field")
    if isinstance(param, str) and isinstance(leaf, str):
        return param, leaf
    return None


def required_id_params(op: Operation) -> list[tuple[str, bool]]:
    """Id-like parameters/body fields the flow resolver may fill.

    Args:
        op: The Operation to inspect.

    Returns:
        (name, in_body) for every *required* id-like path/query/header
        parameter and every required id-like top-level body property.
    """
    found: list[tuple[str, bool]] = []
    for param in op.parameters:
        if param.required and param_noun(op, param.name) is not None:
            found.append((param.name, False))
    body = op.request_body
    if body is not None and body.type == "object":
        for prop_name in body.properties:
            if prop_name in body.required_fields and param_noun(op, prop_name) is not None:
                found.append((prop_name, True))
    return found


def resolve_overrides(
    op: Operation,
    store: ValueStore,
    edge_index: dict[tuple[str, str], DependencyEdge],
    refuted: set[tuple[str, str, str]],
    tried_by_param: dict[tuple[str, str], set[str]],
    param_types: Optional[dict[str, str]] = None,
) -> tuple[dict[str, Any], list[FlowUse]]:
    """Choose real values for an operation's required id-like inputs.

    Args:
        op: The Operation about to be probed.
        store: The shared ValueStore.
        edge_index: (from_op, to_op) -> DependencyEdge lookup.
        refuted: Refuted (consumer, param, producer) triples.
        tried_by_param: (consumer_op, param) -> FlowGroup.keys attempted.
        param_types: Optional name -> schema type, to decide whether a
            plural id parameter wants a comma-joined string or a list.

    Returns:
        (overrides, uses): a name -> value mapping to force into the
        request, and the FlowUse records describing where each value came
        from. Parameters with no candidate are simply absent, so the
        request builder falls back to the spec's example values.
    """
    overrides: dict[str, Any] = {}
    uses: list[FlowUse] = []
    for name, in_body in required_id_params(op):
        ranked = store.candidates(
            op, name, edge_index, refuted, tried_by_param.get((op.op_id, name), set())
        )
        if not ranked:
            continue
        group = ranked[0][1]
        if is_plural_id_name(name):
            chosen = group.values[:2]
            kind = (param_types or {}).get(name, "string")
            overrides[name] = chosen if kind == "array" else ",".join(str(v) for v in chosen)
        else:
            chosen = group.values[:1]
            overrides[name] = chosen[0]
        uses.append(FlowUse(param=name, group=group, values=list(chosen), in_body=in_body))
    return overrides, uses


def has_untried_candidate(
    op: Operation,
    store: ValueStore,
    edge_index: dict[tuple[str, str], DependencyEdge],
    refuted: set[tuple[str, str, str]],
    tried_by_param: dict[tuple[str, str], set[str]],
) -> bool:
    """Whether any required id-like input still has an unattempted value."""
    return any(
        store.candidates(op, name, edge_index, refuted, tried_by_param.get((op.op_id, name), set()))
        for name, _ in required_id_params(op)
    )


def all_required_ids_satisfiable(
    op: Operation,
    store: ValueStore,
    edge_index: dict[tuple[str, str], DependencyEdge],
    refuted: set[tuple[str, str, str]],
    tried_by_param: dict[tuple[str, str], set[str]],
) -> bool:
    """Whether every required id-like input has a candidate right now."""
    return all(
        store.candidates(op, name, edge_index, refuted, tried_by_param.get((op.op_id, name), set()))
        for name, _ in required_id_params(op)
    )


def verified_pairs(edges: Iterable[DependencyEdge]) -> list[tuple[str, str]]:
    """(from_op, to_op) for every edge a live request has verified."""
    return [(e.from_op, e.to_op) for e in edges if e.edge_type in VERIFIED_EDGE_TYPES]
