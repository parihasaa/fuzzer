"""Central repository for every LLM prompt template used across agents.

Per Section 0.2 of the spec: "All LLM prompts must live in
src/fuzzer/llm/prompts.py. Do not embed prompt strings in agent code."
Agents import the template constants and the render() helper from here.
"""

from __future__ import annotations

import json
import re

from jinja2 import Template

DEPENDENCY_INFERENCE_PROMPT = """
You are a REST API architecture analyst. Given the operations below, identify producer-consumer dependencies.
An edge A -> B means: operation B likely requires an identifier or resource produced by operation A.

Operations:
{{ operations_json }}

Respond in strict JSON format:
{
  "edges": [
    {"from_op": "<op_id>", "to_op": "<op_id>", "reason": "<short>", "confidence": 0.0-1.0}
  ]
}
Rules:
- Only include edges you are >=60% confident about.
- Do not include edges where A == B.
- Prefer edges backed by shared field names OR shared resource concepts.
"""

SEMANTIC_VERIFICATION_PROMPT = """
You are verifying whether two API parameters refer to the same underlying concept.
Parameter A: name="{{ a_name }}", description="{{ a_desc }}", type={{ a_type }}
Parameter B: name="{{ b_name }}", description="{{ b_desc }}", type={{ b_type }}

Respond in strict JSON:
{"equivalent": true|false, "confidence": 0.0-1.0, "reason": "<short>"}
"""

VALUE_GENERATION_PROMPT = """
Generate a realistic value for the following API parameter.
Parameter: {{ param_name }}
Type: {{ param_type }}
Description: {{ param_desc }}
Constraints: {{ constraints }}
Previous successful values (few-shot): {{ past_values }}

Return ONLY the raw value, no quotes unless the type is string.
"""

NEXT_REQUEST_SELECTION_PROMPT = """
You are the scheduler for an API fuzzer. Choose which single operation to call next to reveal maximum new information.
Current graph state:
- Total operations: {{ num_ops }}
- Verified edges: {{ verified_edges }}
- Unverified candidate edges: {{ unverified_edges }}
- Requests remaining: {{ budget }}

Candidates (top 10 by heuristic score):
{{ candidate_summaries }}

Respond in strict JSON:
{"op_id": "<chosen op>", "reason": "<one sentence>"}
"""

EVIDENCE_EXPLANATION_PROMPT = """
You are writing a plain-language explanation of security findings that deterministic checks
have ALREADY confirmed. You are not being asked to judge whether these are real issues --
that has already been decided. Your only job is to explain, in 1-3 sentences, why the
evidence below is a genuine concern and what risk it implies for someone reading the report.

Do NOT invent additional findings beyond what is listed. Do NOT contradict, downgrade, or
cast doubt on the findings below. Do NOT speculate about causes that aren't supported by the
evidence shown. If you cannot add a genuinely useful explanation beyond restating the finding
type, keep your answer short and say so plainly rather than padding it with speculation.

Request: {{ request_summary }}
Response status: {{ status }}

Findings already confirmed by deterministic checks:
{{ findings_summary }}

Response body (for context only, not for identifying NEW findings):
{{ response_body_preview }}

Respond in strict JSON:
{"explanation": "<1-3 sentence plain-language explanation referencing ONLY the findings listed above>"}
"""

ORACLE_ANALYSIS_PROMPT = """Analyze whether the following API response indicates a bug.
Request: {{ request_summary }}
Response (status={{ status }}):
{{ response_body_preview }}

Consider: schema mismatch, information disclosure (stack traces, internal paths), inconsistent state, unexpected auth behavior.
Respond in strict JSON:
{"is_bug": true|false, "bug_type": "<category>", "severity": "info|low|medium|high|critical", "reason": "<short>"}
"""

DOM_NAVIGATION_PROMPT = """
You are helping a fuzzer log into a website. Given this HTML snippet, identify the CSS selectors for the username field, password field, and submit button.
HTML (truncated):
{{ html_preview }}

Respond in strict JSON:
{"username_selector": "<CSS>", "password_selector": "<CSS>", "submit_selector": "<CSS>"}
"""


def render(template: str, **variables: object) -> str:
    """Render one of the module-level prompt templates with Jinja2.

    Args:
        template: One of the *_PROMPT constants defined in this module.
        **variables: Named values substituted into the template's {{ }}
            placeholders.

    Returns:
        The fully rendered prompt string, ready to send to the LLM.

    Raises:
        jinja2.exceptions.UndefinedError: If a placeholder in the template
            has no corresponding keyword argument and Jinja2's default
            undefined behavior is triggered during rendering.
    """
    return Template(template).render(**variables)


def extract_json(raw: str):
    """Extract and parse a JSON object/array from raw LLM output.

    LLMs (Groq's Llama models especially) frequently ignore "respond in
    strict JSON" instructions and wrap the JSON in markdown code fences
    (```json ... ```) or prepend a sentence of preamble before it, which
    breaks a naive json.loads(raw) with "Expecting value: line 1 column 1".
    This strips fences/preamble and locates the first balanced {...} or
    [...] block before parsing.

    Args:
        raw: The raw text returned by the LLM.

    Returns:
        The parsed JSON value (dict or list).

    Raises:
        json.JSONDecodeError: If no valid JSON object/array can be found
            anywhere in the text.
    """
    text = raw.strip()

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start_chars = "{["
    start = next((i for i, ch in enumerate(text) if ch in start_chars), None)
    if start is None:
        raise json.JSONDecodeError("No JSON object/array found in LLM output", text, 0)

    end_char = "}" if text[start] == "{" else "]"
    end = text.rfind(end_char)
    if end == -1 or end <= start:
        raise json.JSONDecodeError("No JSON object/array found in LLM output", text, 0)

    return json.loads(text[start : end + 1])