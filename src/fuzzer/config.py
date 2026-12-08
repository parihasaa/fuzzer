"""Loads config/default.yaml, resolves ${VAR} environment references, and
returns a validated Settings object.

Per Section 6.1 of the spec:
  - Load .env via load_dotenv() at import.
  - Recursively look for ${VAR} strings and fill them from os.environ.
  - On validation failure, output the path and sys.exit(1).
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import structlog
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = structlog.get_logger(component="config")

# Load environment variables as soon as this module is imported, so that any
# ${VAR} reference in config/default.yaml can be resolved on first use.
load_dotenv()

_ENV_REF_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")

# Marker for a ${VAR} reference whose variable is not set. Such keys are
# dropped from the resolved config instead of becoming "", so the agents'
# `.get(key, default)` fallbacks actually apply. Previously an unset
# EMBEDDING_MODEL became "" and crashed SentenceTransformer(""), and an
# unset GROQ_MODEL_* silently replaced the intended default with "".
_UNSET = object()


class RuntimeConfig(BaseModel):
    """Top-level runtime knobs (Section 3.3 `runtime:` block)."""

    log_level: str
    max_concurrent_requests: int
    default_timeout_seconds: int
    data_dir: str


class Settings(BaseSettings):
    """Fully validated, environment-resolved application configuration.

    The nested sections below (dependency_discovery, agents, knowledge, llm,
    gnn, reporting) intentionally remain loosely typed (dict[str, Any]) per
    the spec's public API for this module -- they mirror the exact nesting
    structure found in config/default.yaml, and are consumed by each agent
    via simple dict lookups (e.g. settings.agents["semantic"]["similarity_threshold"]).
    """

    model_config = SettingsConfigDict(extra="allow")

    runtime: RuntimeConfig
    dependency_discovery: dict[str, Any]
    agents: dict[str, Any]
    knowledge: dict[str, Any]
    llm: dict[str, Any]
    gnn: dict[str, Any]
    reporting: dict[str, Any]


def resolve_env_refs(data: Any) -> Any:
    """Recursively replace ${VAR} string values with os.environ[VAR].

    Args:
        data: A raw structure (dict, list, str, or scalar) freshly parsed
            from YAML, which may contain ${VAR}-style environment references
            at any nesting depth.

    Returns:
        The same structure with every ${VAR} reference replaced by its
        resolved environment value. References to undefined (or empty)
        environment variables are omitted from the result and a warning is
        logged, so consumers fall back to their own `.get(key, default)`.

    Raises:
        None. Missing environment variables are omitted rather than
        raising, so that partially-configured environments can still be
        inspected (validation failures surface at the Settings
        construction step instead).
    """
    resolved = _resolve(data)
    if resolved is _UNSET:
        return ""  # a bare, unresolvable "${VAR}" string: keep the legacy result
    return resolved


def _resolve(data: Any) -> Any:
    """Internal worker for resolve_env_refs() that may return _UNSET."""
    if isinstance(data, dict):
        out = {}
        for key, value in data.items():
            resolved = _resolve(value)
            if resolved is not _UNSET:
                out[key] = resolved
        return out
    if isinstance(data, list):
        return [item for item in (_resolve(i) for i in data) if item is not _UNSET]
    if isinstance(data, str):
        match = _ENV_REF_PATTERN.match(data)
        if match:
            var_name = match.group(1)
            value = os.environ.get(var_name)
            if value is None or value == "":
                logger.warning("env_ref_unresolved", var_name=var_name)
                return _UNSET
            return value
        return data
    return data


def load_settings(config_path: str = "config/default.yaml") -> Settings:
    """Load, resolve, and validate the application configuration.

    Args:
        config_path: Filesystem path to the YAML config file.

    Returns:
        A fully validated Settings instance.

    Raises:
        SystemExit: If the file cannot be read/parsed, or if the resolved
            data fails Settings validation. In both cases the offending
            path is printed before exiting with status 1, per Section 6.1's
            "output the path and sys.exit(1)" rule.
    """
    path = Path(config_path)
    if not path.is_file():
        print(f"Config file not found: {path}", file=sys.stderr)
        sys.exit(1)

    try:
        raw_text = path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text) or {}
    except (OSError, yaml.YAMLError) as exc:
        print(f"Failed to read/parse config at {path}: {exc}", file=sys.stderr)
        sys.exit(1)

    resolved_data = resolve_env_refs(raw_data)

    try:
        return Settings(**resolved_data)
    except ValidationError as exc:
        print(f"Invalid configuration at {path}:\n{exc}", file=sys.stderr)
        sys.exit(1)