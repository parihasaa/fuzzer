"""The Agent Interface Contract every agent in the pipeline must satisfy.

Per Section 5.2:
  - Every agent has a class-level "name" matching its file.
  - Every agent declares "dependencies" as a list of agent names that must
    run before it.
  - run(state) is the only entry point invoked by the orchestrator.
  - run() must return a FuzzerState.
  - Agents must not import each other; they communicate only through state.
  - Agents may import from knowledge/, llm/, models.py, and config.py.
  - Any exception raised in run() must be logged with structlog and
    re-raised as an AgentError.
  - Long-running operations must yield periodically via anyio.sleep(0).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import ClassVar

import structlog

from fuzzer.models import FuzzerState


class AgentError(Exception):
    """Wraps any exception raised inside an agent's run() method.

    The original exception is preserved via __cause__ (raised with
    `raise AgentError(...) from exc`), so tracebacks remain inspectable.
    """


class BaseAgent(ABC):
    """Abstract base class every pipeline agent must inherit from.

    Attributes:
        name: Class-level identifier matching the agent's module file name
            (e.g. "spec_parser" for agents/spec_parser.py).
        dependencies: Names of other agents that must have already run
            before this agent runs, per the orchestrator's build_graph().
        settings: The validated Settings object for this run.
        logger: A structlog logger bound with this agent's name.
    """

    name: ClassVar[str] = ""
    dependencies: ClassVar[list[str]] = []

    def __init__(self, settings: object) -> None:
        """Initialize the agent.

        Args:
            settings: The application Settings (see fuzzer.config.Settings).
        """
        self.settings = settings
        self.logger = structlog.get_logger(agent=self.name)

    @abstractmethod
    async def run(self, state: FuzzerState) -> FuzzerState:
        """Execute the agent's logic. Must return an updated state.

        Args:
            state: The shared FuzzerState produced by upstream agents.

        Returns:
            The updated FuzzerState (may be the same instance mutated in
            place, or a newly constructed instance).

        Raises:
            AgentError: If any unhandled exception occurs during execution.
        """
        ...

    async def _log_start(self) -> None:
        """Log agent start. Call at the top of run()."""
        self.logger.info("agent_start")

    async def _log_end(self, duration_ms: float) -> None:
        """Log agent completion. Call at the bottom of run().

        Args:
            duration_ms: Wall-clock duration of the run() call, in ms.
        """
        self.logger.info("agent_end", duration_ms=duration_ms)

    async def run_with_logging(self, state: FuzzerState) -> FuzzerState:
        """Convenience wrapper: logs start/end, times the call, and converts
        any unhandled exception into an AgentError. The orchestrator calls
        this instead of run() directly so that every agent gets uniform
        error handling and timing without duplicating boilerplate in each
        agent implementation.

        Args:
            state: The shared FuzzerState produced by upstream agents.

        Returns:
            The updated FuzzerState.

        Raises:
            AgentError: Wraps any exception raised by self.run().
        """
        await self._log_start()
        start = time.monotonic()
        try:
            result = await self.run(state)
        except AgentError:
            raise
        except Exception as exc:  # noqa: BLE001 - intentional catch-all per contract
            self.logger.error("agent_failed", error=str(exc), error_type=type(exc).__name__)
            raise AgentError(f"{self.name} failed: {exc}") from exc
        duration_ms = (time.monotonic() - start) * 1000
        await self._log_end(duration_ms)
        return result