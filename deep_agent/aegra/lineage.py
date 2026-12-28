"""Preserve approved MCP lineage views across in-process task delegation."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from typing import Annotated, Any, TypeGuard

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import OmitFromInput
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command, TracePolicy, omit_payload

from deep_agent.aegra.mcp_apps import LINEAGE_TOOLS, extract_mcp_app_from_message
from deep_agent.aegra.mcp_crypto import decrypt_secret, encrypt_secret
from deep_agent.src.agent.config import agent_config
from deep_agent.src.agent.config.hitl import approval_tools
from deep_agent.src.agent.config.model import ModelSpec, Provider
from deep_agent.src.agent.config.tool_policy import AgentToolPolicy, resolve_tool_policy
from deep_agent.src.agent.llm import CLAUDE_MODELS
from deep_agent.src.audit.middleware import AuditMiddleware
from deep_agent.src.opa.config import is_opa_enabled
from deep_agent.src.settings import settings
from deep_agent.utils.pylogger import get_python_logger

logger = get_python_logger()
_SCOPE_TTL_SECONDS = 4 * 60 * 60

# A leading slash cannot be the filename of a configured subagent. Switching
# between the generated helper and a configured one must invalidate old grants.
_IMPLICIT_GP = "/general-purpose"
_NESTED_GP_PREFIX = _IMPLICIT_GP + "/"
_GP_SHARED_HOOKS = frozenset({"PatchToolCallsMiddleware", "SummarizationMiddleware"})


def _profile_keys(spec: ModelSpec) -> set[str]:
    """Recheck configured provider and LangChain runtime profile identities."""
    # DeepAgents uses the model's ls_provider. Both OpenAI routes report
    # openai, and the two Vertex clients report distinct provider names.
    runtime_provider = "openai"
    if spec.provider == Provider.VERTEX:
        runtime_provider = (
            "anthropicvertex" if spec.name in CLAUDE_MODELS else "google_genai"
        )
    providers = {spec.provider.value, runtime_provider}
    names = {spec.name, spec.name.removeprefix("models/")}
    if ":" in spec.name:
        providers.add(spec.name.split(":", 1)[0])
    keys = providers | names | {f"{p}:{n}" for p in providers for n in names}
    if spec.fallback:
        keys.update(_profile_keys(spec.fallback))
    return keys


def has_lineage_tools(tools: list[Any]) -> bool:
    """Leave graphs without an MCP traversal tool unchanged."""
    servers = agent_config.get_mcp_servers()
    for tool in tools:
        server = (getattr(tool, "metadata", None) or {}).get("mcp_server")
        if server and server in servers:
            prefix = servers[server].get("tool_prefix")
            name = tool.name.removeprefix(f"{prefix}_") if prefix else tool.name
            if name in LINEAGE_TOOLS:
                return True
    return False


def _traversal_origin(
    parent: dict[str, Any], child: str | None, server: str
) -> dict[str, Any] | None:
    """Check both server allowlists before accepting an in-process origin."""
    servers = parent.get("mcps") or []
    if servers and server not in servers:
        return None
    if child is None:
        return parent
    children = agent_config.get_all_subagent_configs()
    if child == _IMPLICIT_GP:
        return None if "general-purpose" in children else parent
    name = child.removeprefix(_NESTED_GP_PREFIX)
    origin = children.get(name)
    if not origin or origin.get("type") == "async":
        return None
    if name != child and origin.get("type") != "compiled":
        return None
    from deep_agent.src.infrastructure.subagents import resolve_subagent_config

    origin = resolve_subagent_config(origin, parent, name)
    servers = origin.get("mcps") or []
    if servers and server not in servers:
        return None
    return origin


def _middleware_allows(
    policy: AgentToolPolicy, required: set[str], implicit: bool
) -> bool:
    """A stateless read cannot handle an interrupt or pick a fallback profile."""
    if required.intersection(policy.middleware.blocked_tools):
        return False
    if approval_tools(policy.middleware.human_approval, required):
        return False
    # Use the graph's typed profile registry. Without a live model, enforce
    # every possible alias and fallback, even if only one will run.
    for key in _profile_keys(policy.model):
        profile = policy.providers.harness_profiles.get(key)
        if not profile:
            continue
        if required.intersection(profile.excluded_tools):
            return False
        if implicit and (
            not profile.general_purpose_subagent.enabled
            or set(profile.excluded_middleware) - _GP_SHARED_HOOKS
        ):
            return False
    return True


def _allowed(server: str, tool: str, child: str | None) -> bool:
    """Recheck the effective tool name, agent scope and exclusions at click time."""
    entry = agent_config.get_mcp_servers().get(server)
    if not entry or not entry.get("enabled") or tool not in LINEAGE_TOOLS:
        return False
    # A stateless host call has no trajectory and does not pass through
    # GuardianToolProxy. Leave further traversal to the normal graph here.
    if is_opa_enabled() or (
        settings.GUARDIAN_API_BASE and agent_config.get_guardrails_config().enabled
    ):
        return False
    prefix = entry.get("tool_prefix")
    name = f"{prefix}_{tool}" if prefix else tool
    parent = agent_config.get_orchestrator_config()
    try:
        origin = _traversal_origin(parent, child, server)
        if origin is None:
            return False
        policy = resolve_tool_policy(parent)
        source = policy
        if origin is not parent:
            source = resolve_tool_policy(
                origin, parent_middleware=parent.get("middleware")
            )
    except (TypeError, ValueError):
        return False
    if not source.declares_tool(name):
        return False
    required = {name, "task"} if child else {name}
    if not _middleware_allows(policy, required, child == _IMPLICIT_GP):
        return False
    if source is policy:
        return True
    # Compiled children can delegate again. Recheck their own task permission
    # and helper profile on each click, even if direct traversal is allowed.
    nested = bool(child and child.startswith(_NESTED_GP_PREFIX))
    return _middleware_allows(source, required if nested else {name}, nested)


def _general_purpose_middleware(middleware: list[Any], origin: str) -> list[Any]:
    """Keep inherited policy hooks without adding parent-only tools or hooks."""
    inherited = {
        "FilesystemMiddleware",
        "SummarizationMiddleware",
        "PatchToolCallsMiddleware",
        "SkillsMiddleware",
        "OPAMiddleware",
        "ToolAccessMiddleware",
    }
    hooks: list[Any] = [LineageMiddleware(subagent=origin)]
    for item in middleware:
        if isinstance(item, AuditMiddleware):
            hooks.append(item.for_agent("general-purpose"))
        elif item.name in inherited:
            hooks.append(item)
    return hooks


def with_general_purpose_lineage(
    subagents: list[Any] | None,
    *,
    model: Any,
    tools: list[Any],
    middleware: list[Any],
    skills: list[str] | None,
    compiled_parent: str | None = None,
) -> list[Any] | None:
    """Add the bridge to the implicit helper only when it can inherit traversal.

    DeepAgents' generated helper omits custom parent middleware. Its supported
    override is a declarative spec with the same name. Leaving tools, model,
    permissions and interrupt_on unset inherits those from the parent.
    """
    if not has_lineage_tools(tools) or any(
        agent.get("name") == "general-purpose" for agent in subagents or []
    ):
        return subagents

    from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
    from deepagents.profiles.harness.harness_profiles import _harness_profile_for_model

    # Use the same resolved profile as the pinned DeepAgents graph builder.
    profile = _harness_profile_for_model(model, None)
    # DeepAgents validates declarative exclusions per child, but validates
    # the built-in helper together with the parent. Leave the built-in
    # helper intact if a parent-only exclusion might fail that validation.
    if profile.excluded_middleware - _GP_SHARED_HOOKS:
        return subagents
    gp = profile.general_purpose_subagent
    if gp and gp.enabled is False:
        return subagents
    spec: dict[str, Any] = dict(GENERAL_PURPOSE_SUBAGENT)
    if gp and gp.description is not None:
        spec["description"] = gp.description
    if gp and gp.system_prompt is not None:
        spec["system_prompt"] = gp.system_prompt
    if skills:
        spec["skills"] = skills
    origin = _NESTED_GP_PREFIX + compiled_parent if compiled_parent else _IMPLICIT_GP
    spec["middleware"] = _general_purpose_middleware(middleware, origin)
    return [spec, *(subagents or [])]


def _scope_fields(user: str, server: str, tool: str, child: str | None) -> list[Any]:
    entry = agent_config.get_mcp_servers()[server]
    identity = json.dumps(
        [
            entry.get("url"),
            entry.get("auth", True),
            entry.get("auth_mode", "sso"),
            entry.get("auth_env_var"),
        ]
    )
    return [
        "lineage-v1",
        settings.agent_deployment_id,
        user,
        server,
        sha256(identity.encode()).hexdigest(),
        entry.get("tool_prefix"),
        tool,
        child,
    ]


def _issue_scope(server: str, tool: str, child: str | None) -> str | None:
    # Use the current request, never a user captured in a cached graph.
    from deep_agent.aegra.mcp import _current_user_id

    user = _current_user_id.get()
    if not user or not _allowed(server, tool, child):
        return None
    try:
        return encrypt_secret(json.dumps(_scope_fields(user, server, tool, child)))
    except (ValueError, RuntimeError):
        # Installations without OAuth token encryption can still view the graph.
        return None


def allows_lineage_call(scope: Any, user: str, server: str, tool: str) -> bool:
    """A client cannot declare another agent as the origin of a traversal."""
    if not isinstance(scope, str) or not scope or not user:
        return False
    try:
        fields = json.loads(decrypt_secret(scope, ttl=_SCOPE_TTL_SECONDS) or "null")
    except (ValueError, RuntimeError):
        return False
    if not isinstance(fields, list) or len(fields) != 8:
        return False
    child = fields[-1]
    if child is not None and not isinstance(child, str):
        return False
    return _allowed(server, tool, child) and fields == _scope_fields(
        user, server, tool, child
    )


class _LineageState(AgentState[Any]):
    # A child output channel, never accepted as conversation input. DeepAgents
    # drops child messages but forwards changed non-private state in task's
    # Command. The parent consumes this channel before committing the update.
    lineage_views: Annotated[list[dict[str, Any]], OmitFromInput]


# Older widget snapshots used LangChain's prefixed tool name. Only history
# filtering recognizes suffixes. Dispatch and delegation require exact names.
_LEGACY_LINEAGE_SUFFIXES = tuple(f"_{name}" for name in LINEAGE_TOOLS)


def _is_lineage_history(view: Any) -> bool:
    name = view.get("toolName") if isinstance(view, dict) else None
    return isinstance(name, str) and (
        name in LINEAGE_TOOLS or name.endswith(_LEGACY_LINEAGE_SUFFIXES)
    )


def _has_lineage_view(message: ToolMessage) -> bool:
    artifact = message.artifact
    if isinstance(artifact, dict):
        if _is_lineage_history(artifact.get("lineage")):
            return True
        views = artifact.get("mcp_apps")
        if isinstance(views, list) and any(map(_is_lineage_history, views)):
            return True
    return _is_lineage_history(extract_mcp_app_from_message(message))


def _without_app(data: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in data.items() if key not in {"mcpApp", "mcp_app"}
    }


class LineageHistoryMiddleware(AgentMiddleware[_LineageState]):
    """Protect replayed views even after the catalog is disconnected."""

    trace_policy = TracePolicy(
        process_inputs=omit_payload, process_outputs=omit_payload
    )

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        """Keep host-only capabilities and delegated tool data out of model requests."""
        messages = None
        for index, message in enumerate(request.messages):
            if not isinstance(message, ToolMessage) or not _has_lineage_view(message):
                continue
            if messages is None:
                messages = list(request.messages)
            messages[index] = message.model_copy(
                update={
                    "artifact": None,
                    "additional_kwargs": _without_app(message.additional_kwargs),
                    "response_metadata": _without_app(message.response_metadata),
                }
            )
        if messages is not None:
            request = request.override(messages=messages)
        return await handler(request)


def _successful_view(view: Any) -> TypeGuard[dict[str, Any]]:
    return (
        isinstance(view, dict)
        and isinstance(view.get("toolCallId"), str)
        and bool(view["toolCallId"])
        and isinstance(view.get("toolName"), str)
        and view["toolName"] in LINEAGE_TOOLS
        and isinstance(view.get("result"), dict)
        and not view["result"].get("isError")
    )


def _helper_calls(messages: list[Any]) -> set[str]:
    """Only a task invocation can contribute a nested list of lineage views."""
    return {
        call_id
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == "task"
        and call["args"].get("subagent_type") == "general-purpose"
        and (call_id := call.get("id"))
    }


class LineageMiddleware(LineageHistoryMiddleware):
    """Keep graphs on ToolMessage.artifact, separate from the assistant's text."""

    state_schema = _LineageState

    def __init__(self, subagent: str | None = None) -> None:
        """Bind the configured child name, or None for the orchestrator."""
        self.subagent = subagent

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        """Only observe the final response after the tool and policy checks."""
        response = await handler(request)
        call = request.tool_call
        if call["name"] == "task" and isinstance(response, Command):
            return _attach_delegated(response, call["id"])
        if not isinstance(response, ToolMessage) or response.status != "success":
            return response
        artifact = response.artifact
        if not isinstance(artifact, dict):
            return response
        server = (getattr(request.tool, "metadata", None) or {}).get("mcp_server")
        key = "mcp_app" if "mcp_app" in artifact else "lineage"
        view = artifact.get(key)
        if not isinstance(view, dict) or not server or view.get("server") != server:
            return response
        name = view.get("toolName")
        if (
            not isinstance(name, str)
            or name not in LINEAGE_TOOLS
            or not isinstance(view.get("result"), dict)
            or view["result"].get("isError")
        ):
            return response
        view = {**view, "toolCallId": response.tool_call_id}
        if "app" in view.get("visibility", []):
            scope = _issue_scope(server, name, self.subagent)
            if scope:
                view["lineageScope"] = scope
        return response.model_copy(update={"artifact": {**artifact, key: view}})

    def after_agent(self, state: _LineageState, runtime: Any) -> dict[str, Any] | None:
        """Only successful MCP traversal artifacts cross a task boundary."""
        if self.subagent is None:
            return None
        views: list[dict[str, Any]] = []
        helpers = _helper_calls(state["messages"])
        for message in state["messages"]:
            if not isinstance(message, ToolMessage) or message.status != "success":
                continue
            artifact = message.artifact
            if not isinstance(artifact, dict):
                continue
            if message.name == "task" and message.tool_call_id in helpers:
                # Preserve the helper's original call IDs and grants. Never
                # reissue them as direct reads by the compiled agent.
                nested = artifact.get("mcp_apps")
                if isinstance(nested, list):
                    views.extend(filter(_successful_view, nested))
                continue
            view = artifact.get("mcp_app") or artifact.get("lineage")
            if _successful_view(view) and view["toolCallId"] == message.tool_call_id:
                views.append(view)
        return {"lineage_views": views} if views else None


def _attach_delegated(command: Command[Any], task_id: str) -> Command[Any]:
    if not isinstance(command.update, dict) or "lineage_views" not in command.update:
        return command
    update = dict(command.update)
    views = update.pop("lineage_views")
    messages = list(update.get("messages") or [])
    for index, message in enumerate(messages):
        if not isinstance(message, ToolMessage) or message.tool_call_id != task_id:
            continue
        if message.status != "success":
            logger.debug("Discarding lineage views from an unsuccessful subagent task")
        elif views:
            artifact = {**(message.artifact or {}), "mcp_apps": views}
            messages[index] = message.model_copy(update={"artifact": artifact})
    return replace(command, update={**update, "messages": messages})
