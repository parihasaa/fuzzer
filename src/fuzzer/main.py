"""Operational entrypoint: `python -m fuzzer.main run --spec <url_or_path>`.

Loads configuration, runs the full two-phase pipeline via
fuzzer.orchestrator.run_fuzzer, writes a timestamped run report (JSON,
HTML, a minimal SARIF file for the bugs found, and the full request/
response traffic log) under <reporting.output_dir>/<run_id>/, and prints
a summary to the console.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click
import structlog
from rich.console import Console
from rich.table import Table

from fuzzer.config import load_settings
from fuzzer.models import FuzzerState
from fuzzer.orchestrator import run_fuzzer

logger = structlog.get_logger(component="main")
console = Console()


def _build_metrics(state: FuzzerState) -> dict[str, Any]:
    """Summarize a completed run into a metrics.json-ready dict.

    Args:
        state: The final FuzzerState returned by run_fuzzer().

    Returns:
        A JSON-serializable metrics summary.
    """
    return {
        "requests_sent": state.requests_sent,
        "bugs_found": len(state.bugs_found),
        "bugs_by_severity": _count_by_severity(state),
        "bugs_by_confirmation_tier": _count_by_tier(state),
        "graph": {
            "num_nodes": state.graph_state.num_nodes,
            "num_edges": state.graph_state.num_edges,
            "edges_by_type": {k.value: v for k, v in state.graph_state.edges_by_type.items()},
            "coverage_pct": state.graph_state.coverage_pct,
            "attempted_coverage_pct": state.graph_state.attempted_coverage_pct,
            "success_coverage_pct": state.graph_state.success_coverage_pct,
            "status_diversity_score": state.graph_state.status_diversity_score,
            "edge_verification_pct": state.graph_state.edge_verification_pct,
            "chain_coverage_pct": state.graph_state.chain_coverage_pct,
            "unverified_edges_remaining": len(state.graph_state.unverified_edges),
        },
    }


def _count_by_severity(state: FuzzerState) -> dict[str, int]:
    """Tally bugs found by severity level.

    Args:
        state: The final FuzzerState.

    Returns:
        A dict of severity value -> count.
    """
    counts: dict[str, int] = {}
    for bug in state.bugs_found:
        counts[bug.severity.value] = counts.get(bug.severity.value, 0) + 1
    return counts


def _count_by_tier(state: FuzzerState) -> dict[str, int]:
    """Tally bugs found by confirmation tier.

    Args:
        state: The final FuzzerState.

    Returns:
        A dict of confirmation_tier value -> count. Use this to see, at a
        glance, how many findings are CONFIRMED (replay-verified or
        mechanism-inherent) vs. STRONG_CANDIDATE vs. HEURISTIC_OBSERVATION
        (LLM-only, uncorroborated -- treat these as leads, not facts).
    """
    counts: dict[str, int] = {}
    for bug in state.bugs_found:
        counts[bug.confirmation_tier.value] = counts.get(bug.confirmation_tier.value, 0) + 1
    return counts


def _build_sarif(state: FuzzerState) -> dict[str, Any]:
    """Build a minimal SARIF 2.1.0 document from the bugs found.

    Args:
        state: The final FuzzerState.

    Returns:
        A JSON-serializable SARIF document.
    """
    results = [
        {
            "ruleId": bug.type,
            "level": {
                "critical": "error",
                "high": "error",
                "medium": "warning",
                "low": "note",
                "info": "note",
            }.get(bug.severity.value, "warning"),
            "message": {"text": f"{bug.type} on {bug.operation}: {json.dumps(bug.evidence)[:500]}"},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": bug.request.url},
                    }
                }
            ],
        }
        for bug in state.bugs_found
    ]
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": "fuzzer", "version": "0.1.0"}}, "results": results}],
    }


def _build_request_log_payload(state: FuzzerState) -> dict[str, Any]:
    """Build the request_response_log.json-ready payload for this run.

    Pulls from `state.request_log`, which already holds one flat,
    redacted (auth headers only -- bodies are left intact on purpose)
    record per request/response exchange, populated by the orchestrator's
    `_safe_send` choke point across every pass (dependency probing, BOLA,
    SQLi, JWT, NoSQLi, BFLA, mass assignment, edge-closure sweep, replay
    verification, etc).

    Args:
        state: The final FuzzerState returned by run_fuzzer().

    Returns:
        A JSON-serializable dict with a generation timestamp, the total
        request count, and the full ordered list of exchanges.
    """
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_requests": len(state.request_log),
        "entries": [entry.model_dump(mode="json") for entry in state.request_log],
    }


def _build_graph_payload(state: FuzzerState) -> dict[str, Any]:
    """Build the node/edge JSON payload for the embedded interactive graph.

    Args:
        state: The final FuzzerState.

    Returns:
        A dict with "nodes" and "edges" lists, vis-network-compatible,
        each edge tagged with its provenance (spec-derived, runtime-
        confirmed, or runtime-discovered) and whether it leads to an
        operation with at least one bug (a "vulnerability path").
    """
    vulnerable_ops = {bug.operation for bug in state.bugs_found}

    nodes = []
    if state.ir is not None:
        for op in state.ir.operations:
            is_vulnerable = op.op_id in vulnerable_ops
            nodes.append(
                {
                    "id": op.op_id,
                    "label": op.op_id,
                    "title": f"{op.method} {op.path}" + (" -- has findings" if is_vulnerable else ""),
                    "color": "#e74c3c" if is_vulnerable else "#3498db",
                    "shape": "box",
                }
            )

    # Provenance color coding: spec-derived (blue-gray family) vs
    # runtime-confirmed (green, a spec-predicted edge that live traffic
    # verified) vs runtime-discovered (orange, an edge the OAS spec never
    # mentioned at all -- the layered-discovery contribution).
    provenance_colors = {
        "static_schema": "#95a5a6",
        "semantic": "#95a5a6",
        "llm_inferred": "#95a5a6",
        "path_hierarchy": "#95a5a6",
        "example_mined": "#95a5a6",
        "runtime_confirmed": "#27ae60",
        "runtime_discovered": "#e67e22",
    }

    edges = []
    for edge in state.dependency_edges:
        leads_to_vulnerability = edge.to_op in vulnerable_ops
        base_color = provenance_colors.get(edge.edge_type.value, "#95a5a6")
        edges.append(
            {
                "from": edge.from_op,
                "to": edge.to_op,
                "arrows": "to",
                "color": {"color": "#c0392b" if leads_to_vulnerability else base_color},
                "width": 3 if leads_to_vulnerability else 1,
                "dashes": edge.confidence < 1.0,
                "title": (
                    f"{edge.edge_type.value} (confidence={edge.confidence:.2f}, "
                    f"alpha={edge.alpha:.1f}, beta={edge.beta:.1f})"
                    + (" -- LEADS TO A FINDING" if leads_to_vulnerability else "")
                ),
            }
        )

    return {"nodes": nodes, "edges": edges}


def _build_html_report(state: FuzzerState, metrics: dict[str, Any]) -> str:
    """Build a self-contained HTML dashboard for a completed run.

    Args:
        state: The final FuzzerState.
        metrics: The metrics dict from _build_metrics().

    Returns:
        A complete HTML document as a string, including an embedded
        interactive graph (vis-network, via CDN) that needs no live Neo4j
        connection to view -- colored by discovery provenance (gray =
        spec-derived, green = runtime-confirmed, orange = runtime-
        discovered / undeclared-by-the-spec) and by vulnerability path
        (red = leads to an operation with at least one finding).
    """
    tier_rank = {"confirmed": 0, "strong_candidate": 1, "heuristic_observation": 2}
    sorted_bugs = sorted(state.bugs_found, key=lambda b: tier_rank.get(b.confirmation_tier.value, 3))
    rows = "".join(
        f"<tr class='tier-{bug.confirmation_tier.value}'>"
        f"<td>{bug.bug_id[:8]}</td><td>{bug.type}</td><td>{bug.severity.value}</td>"
        f"<td>{bug.confirmation_tier.value}</td><td>{bug.operation}</td></tr>"
        for bug in sorted_bugs
    )
    graph_payload = json.dumps(_build_graph_payload(state)).replace("</script>", "<\\/script>")

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Fuzzer Report</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/vis-network/9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  body {{ font-family: sans-serif; margin: 2rem; }}
  .metrics {{ display: flex; flex-wrap: wrap; gap: 1.5rem; margin-bottom: 1.5rem; }}
  .metric {{ background: #f4f4f4; padding: 0.75rem 1rem; border-radius: 6px; }}
  .metric b {{ display: block; font-size: 1.3rem; }}
  #graph {{ width: 100%; height: 600px; border: 1px solid #ccc; margin-bottom: 1.5rem; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
  th {{ background: #333; color: white; }}
  tr.tier-confirmed {{ background: #ffe5e5; }}
  tr.tier-strong_candidate {{ background: #fff8e1; }}
  tr.tier-heuristic_observation {{ color: #888; }}
  .legend span {{ display: inline-block; margin-right: 1.2rem; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
</style>
</head>
<body>
<h1>Fuzzer Run Report</h1>
<div class="metrics">
  <div class="metric"><b>{metrics['requests_sent']}</b>Requests sent</div>
  <div class="metric"><b>{metrics['bugs_found']}</b>Total findings</div>
  <div class="metric"><b>{metrics['bugs_by_confirmation_tier'].get('confirmed', 0)}</b>Confirmed</div>
  <div class="metric"><b>{metrics['bugs_by_confirmation_tier'].get('strong_candidate', 0)}</b>Strong candidate</div>
  <div class="metric"><b>{metrics['bugs_by_confirmation_tier'].get('heuristic_observation', 0)}</b>Heuristic (LLM-only)</div>
  <div class="metric"><b>{metrics['graph']['attempted_coverage_pct']:.1f}%</b>Attempted coverage</div>
  <div class="metric"><b>{metrics['graph']['success_coverage_pct']:.1f}%</b>Success coverage</div>
  <div class="metric"><b>{metrics['graph']['chain_coverage_pct']:.1f}%</b>Chain coverage</div>
  <div class="metric"><b>{metrics['graph']['edge_verification_pct']:.1f}%</b>Edge verification</div>
</div>

<h2>Dependency Graph</h2>
<div class="legend">
  <span><span class="swatch" style="background:#95a5a6"></span>Spec-derived</span>
  <span><span class="swatch" style="background:#27ae60"></span>Runtime-confirmed</span>
  <span><span class="swatch" style="background:#e67e22"></span>Runtime-discovered (not in OAS)</span>
  <span><span class="swatch" style="background:#c0392b"></span>Leads to a finding</span>
  <span><span class="swatch" style="background:#e74c3c"></span>Operation has a finding</span>
</div>
<div id="graph"></div>

<h2>Findings</h2>
<table>
<tr><th>ID</th><th>Type</th><th>Severity</th><th>Confirmation</th><th>Operation</th></tr>
{rows}
</table>

<script>
  const graphData = {graph_payload};
  const container = document.getElementById('graph');
  const network = new vis.Network(container, {{
    nodes: new vis.DataSet(graphData.nodes),
    edges: new vis.DataSet(graphData.edges),
  }}, {{
    physics: {{ solver: 'forceAtlas2Based', stabilization: {{ iterations: 150 }} }},
    interaction: {{ hover: true, tooltipDelay: 100 }},
  }});
</script>
</body>
</html>"""


def _write_reports(state: FuzzerState, settings: Any) -> Path:
    """Write JSON/HTML/SARIF reports for a completed run.

    Args:
        state: The final FuzzerState.
        settings: The application Settings.

    Returns:
        The run's output directory path.
    """
    reporting_cfg = (getattr(settings, "reporting", {}) or {}) if settings else {}
    output_dir = Path(reporting_cfg.get("output_dir", "./data/runs"))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics = _build_metrics(state)
    formats = reporting_cfg.get("formats", ["json", "html", "sarif"])

    if "json" in formats:
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if "html" in formats:
        (run_dir / "report.html").write_text(_build_html_report(state, metrics))
    if "sarif" in formats:
        (run_dir / "report.sarif").write_text(json.dumps(_build_sarif(state), indent=2))

    # Full request/response traffic log -- every exchange sent this run
    # (dependency probing, BOLA, SQLi, JWT, NoSQLi, BFLA, mass assignment,
    # edge-closure sweep, replay verification, ...), with auth-bearing
    # header values redacted at capture time by the orchestrator. Written
    # into this same run_dir so it sits literally alongside metrics.json/
    # report.html/report.sarif rather than in a separate flat directory.
    # Controlled by reporting.include_request_log (default on); skipped
    # entirely if nothing was ever sent (e.g. the spec failed to parse).
    if reporting_cfg.get("include_request_log", True) and state.request_log:
        (run_dir / "request_response_log.json").write_text(
            json.dumps(_build_request_log_payload(state), indent=2, default=str)
        )

    return run_dir


@click.group()
def cli() -> None:
    """Fuzzer: multi-agent REST API dependency-discovery and fuzzing framework."""


@cli.command()
@click.option("--spec", "spec_source", required=True, help="URL or local path to the OpenAPI/Swagger spec.")
@click.option("--config", "config_path", default="config/default.yaml", help="Path to the YAML config file.")
def run(spec_source: str, config_path: str) -> None:
    """Run the full fuzzing pipeline against a target API's spec."""
    settings = load_settings(config_path)
    state = asyncio.run(run_fuzzer(settings, spec_source))
    run_dir = _write_reports(state, settings)

    table = Table(title="Fuzzer Run Summary")
    table.add_column("Metric")
    table.add_column("Value")
    confirmed_count = sum(1 for b in state.bugs_found if b.confirmation_tier.value == "confirmed")
    strong_count = sum(1 for b in state.bugs_found if b.confirmation_tier.value == "strong_candidate")
    heuristic_count = sum(1 for b in state.bugs_found if b.confirmation_tier.value == "heuristic_observation")

    table.add_row("Requests sent", str(state.requests_sent))
    table.add_row("Request/response log entries", str(len(state.request_log)))
    table.add_row("Bugs: confirmed", str(confirmed_count))
    table.add_row("Bugs: strong candidate", str(strong_count))
    table.add_row("Bugs: heuristic (unconfirmed)", str(heuristic_count))
    table.add_row("Graph nodes", str(state.graph_state.num_nodes))
    table.add_row("Graph edges", str(state.graph_state.num_edges))
    table.add_row("Coverage: attempted %", f"{state.graph_state.attempted_coverage_pct:.1f}")
    table.add_row("Coverage: success %", f"{state.graph_state.success_coverage_pct:.1f}")
    table.add_row("Coverage: chain %", f"{state.graph_state.chain_coverage_pct:.1f}")
    table.add_row("Edge verification %", f"{state.graph_state.edge_verification_pct:.1f}")
    table.add_row("Report directory", str(run_dir))
    console.print(table)


if __name__ == "__main__":
    cli()