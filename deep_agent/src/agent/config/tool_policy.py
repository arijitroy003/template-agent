"""Resolve the same deployment policy for graph builds and interactive tool reads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from deep_agent.src.agent.config.middleware import ResolvedMiddlewareConfig
from deep_agent.src.agent.config.model import ModelSpec
from deep_agent.src.agent.config.providers import ProvidersFileConfig

DEFAULT_AGENT_MODEL = "gemini-3.1-pro-preview"


@dataclass(frozen=True)
class AgentToolPolicy:
    """Inputs to tool selection, model profile registration and approval checks."""

    model: ModelSpec
    middleware: ResolvedMiddlewareConfig
    providers: ProvidersFileConfig
    tools: list[str] | None
    mcps: list[str]

    def declares_tool(self, name: str) -> bool:
        """Check a discovered tool without rebuilding or auditing a partial manifest."""
        from deep_agent.src.capability.manifest import grants_all_mcp_tools

        if self.tools is not None:
            return isinstance(self.tools, list) and name in self.tools
        return grants_all_mcp_tools(self.tools, self.mcps)


def resolve_tool_policy(
    cfg: dict[str, Any], *, parent_middleware: dict[str, Any] | None = None
) -> AgentToolPolicy:
    """Resolve the graph inputs again for each interactive tool read.

    Pass a resolved subagent config for a child. Interactive callers additionally
    enforce parent middleware, even when the child supplies its own overrides.
    """
    from deep_agent.src.agent.config import agent_config
    from deep_agent.src.agent.config.model import parse_model_config

    model = parse_model_config(cfg.get("model", DEFAULT_AGENT_MODEL))
    overrides = cfg.get("middleware")
    if parent_middleware:
        overrides = {**parent_middleware, **(overrides or {})}
    return AgentToolPolicy(
        model=model,
        middleware=agent_config.resolve_agent_middleware(model.name, overrides),
        providers=agent_config.get_providers_config(),
        tools=cfg.get("tools"),
        mcps=cfg.get("mcps") or [],
    )
