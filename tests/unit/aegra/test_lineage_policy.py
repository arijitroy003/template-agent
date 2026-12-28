"""Check that interactive reads follow graph policy, including on reconfiguration."""

from types import SimpleNamespace

import pytest

from deep_agent.aegra.lineage import _allowed
from deep_agent.src.agent.config import agent_config
from deep_agent.src.agent.config.hitl import build_interrupt_on
from deep_agent.src.agent.config.middleware import (
    MiddlewareFileConfig,
    resolve_middleware,
)
from deep_agent.src.agent.config.providers import (
    HarnessProfileConfig,
    ProvidersFileConfig,
)
from deep_agent.src.agent.config.tool_policy import resolve_tool_policy
from deep_agent.src.capability import resolve_capability_manifest
from deep_agent.src.infrastructure.subagents import resolve_subagent_config
from deep_agent.src.settings import settings

SERVER = "custom-catalog"
TOOL = "traverse_lineage_tool"
NAME = f"catalog_{TOOL}"


@pytest.fixture
def deployment(monkeypatch):
    monkeypatch.setattr(settings, "OPA_ENABLED", False)
    monkeypatch.setattr(settings, "GUARDIAN_API_BASE", None)
    parent = {
        "model": {"provider": "openai-compatibility", "name": "custom"},
        "mcps": [SERVER],
        "middleware": {"human_approval": False},
    }
    child = {"type": "compiled"}
    middleware = MiddlewareFileConfig()
    providers = ProvidersFileConfig()
    servers = {SERVER: {"enabled": True, "tool_prefix": "catalog"}}
    monkeypatch.setattr(agent_config, "get_mcp_servers", lambda: servers)
    monkeypatch.setattr(agent_config, "get_orchestrator_config", lambda: parent)
    monkeypatch.setattr(
        agent_config, "get_all_subagent_configs", lambda: {"analyst": child}
    )
    monkeypatch.setattr(agent_config, "get_providers_config", lambda: providers)
    monkeypatch.setattr(
        agent_config,
        "resolve_agent_middleware",
        lambda name, overrides: resolve_middleware(middleware, name, overrides),
    )
    return SimpleNamespace(
        parent=parent, child=child, middleware=middleware, providers=providers
    )


@pytest.mark.parametrize("child", [None, "analyst"])
@pytest.mark.parametrize(
    "declarations, allowed",
    [
        ({}, True),
        ({"tools": []}, False),
        ({"tools": [NAME]}, True),
        ({"tools": [TOOL]}, False),
    ],
)
def test_graph_and_read_grants_match(deployment, child, declarations, allowed):
    cfg = deployment.parent
    if child:
        deployment.parent["tools"] = []
        deployment.child.update(declarations)
        cfg = resolve_subagent_config(deployment.child, deployment.parent, child)
    else:
        cfg.update(declarations)
    policy = resolve_tool_policy(cfg)
    _, manifest = resolve_capability_manifest(
        policy.tools, [SimpleNamespace(name=NAME)], policy.mcps
    )
    assert manifest.allows(NAME) is allowed
    assert _allowed(SERVER, TOOL, child) is allowed
    assert "mcps" not in deployment.child


@pytest.mark.parametrize(
    "approval",
    [
        {"enabled": True, "exclude": [NAME]},
        {"enabled": True, "exclude": ["task"]},
        {"enabled": True, "exclude": ["task", NAME]},
        {"enabled": True, "mode": "none"},
    ],
)
def test_read_requires_no_graph_interrupt_for_tool_or_delegation(deployment, approval):
    deployment.parent["middleware"]["human_approval"] = approval
    policy = resolve_tool_policy(deployment.parent)
    interrupts = build_interrupt_on(
        policy.middleware.human_approval, [SimpleNamespace(name=NAME)]
    )
    assert _allowed(SERVER, TOOL, None) == (NAME not in interrupts)
    assert _allowed(SERVER, TOOL, "analyst") == ({NAME, "task"}.isdisjoint(interrupts))


def test_recheck_compiled_child_inheritance_and_policy_changes(deployment):
    deployment.child["model"] = {"provider": "vertex_ai", "name": "models/private"}
    assert _allowed(SERVER, TOOL, "analyst")
    profile = HarnessProfileConfig(excluded_tools=[NAME])
    deployment.providers.harness_profiles["google_genai:private"] = profile
    assert not _allowed(SERVER, TOOL, "analyst")
    assert _allowed(SERVER, TOOL, None)
    deployment.providers.harness_profiles.clear()
    deployment.child["middleware"] = {"human_approval": True}
    assert not _allowed(SERVER, TOOL, "analyst")
    deployment.child["middleware"] = {"human_approval": False, "excluded_tools": []}
    assert _allowed(SERVER, TOOL, "analyst")
    deployment.parent["middleware"]["excluded_tools"] = ["task"]
    assert not _allowed(SERVER, TOOL, "analyst")
    deployment.parent["middleware"]["excluded_tools"] = []
    deployment.middleware.defaults.excluded_tools = [NAME]
    assert not _allowed(SERVER, TOOL, "analyst")
    assert not _allowed(SERVER, TOOL, None)


@pytest.mark.parametrize(
    "bad_config",
    [
        {"model": {"name": "bad", "provider": "unknown"}},
        {"middleware": {"excluded_tools": NAME}},
        {"tools": NAME},
    ],
)
def test_invalid_reconfiguration_fails_closed(deployment, bad_config):
    deployment.child.update(bad_config)
    assert not _allowed(SERVER, TOOL, "analyst")


def test_nested_helper_rechecks_the_compiled_agents_own_profile(deployment):
    nested = "/general-purpose/analyst"
    deployment.child["model"] = {
        "provider": "openai-compatibility",
        "name": "vendor:custom",
    }
    assert _allowed(SERVER, TOOL, nested)
    deployment.providers.harness_profiles["vendor"] = HarnessProfileConfig(
        general_purpose_subagent={"enabled": False}
    )
    assert not _allowed(SERVER, TOOL, nested)
    assert _allowed(SERVER, TOOL, "analyst")


@pytest.mark.parametrize(
    "change", ["parent_server", "child_server", "async", "removed"]
)
def test_nested_helper_rechecks_both_agents(deployment, change):
    nested = "/general-purpose/analyst"
    assert _allowed(SERVER, TOOL, nested)
    if change == "parent_server":
        deployment.parent["mcps"] = ["other"]
    elif change == "child_server":
        deployment.child["mcps"] = ["other"]
    elif change == "async":
        deployment.child["type"] = "async"
    else:
        deployment.child.clear()
    assert not _allowed(SERVER, TOOL, nested)
