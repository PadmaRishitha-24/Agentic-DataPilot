"""Central Multi-MCP Client Manager for Agentic DataPilot.

Manages concurrent/independent connections to multiple MCP servers across
`stdio` and `streamable-http` transports, dynamically discovers tools via
`list_tools()`, resolves tool name collisions safely, routes tool calls to
the owning server session, and closes all sessions cleanly.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from config import (
    MCP_CONNECT_TIMEOUT_SECONDS,
    MCP_TOOL_TIMEOUT_SECONDS,
    get_default_mcp_servers,
    get_github_token,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sanitize_error_message(msg: str) -> str:
    """Strip any Bearer tokens or secret-looking values from error messages."""
    sanitized = re.sub(r"(Bearer\s+)[A-Za-z0-9_\-\.=]+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    sanitized = re.sub(r"(gh[pousr]_[A-Za-z0-9_]+)", "[REDACTED_TOKEN]", sanitized)
    return sanitized


class _ServerConnection:
    """Internal runtime state for a single managed MCP server."""

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config)
        self.name: str = config["name"]
        self.display_name: str = config.get("display_name") or self.name
        self.transport: str = config.get("transport", "stdio")
        self.endpoint: str = config.get("url") or (
            f"python -m {config['module']}" if config.get("module") else str(config.get("command", ""))
        )
        self.optional: bool = bool(config.get("optional", False))
        self.description: str = config.get("description", "")

        self.exit_stack: Optional[AsyncExitStack] = None
        self.session: Optional[ClientSession] = None
        self.status: str = "disconnected"
        self.error_message: Optional[str] = None
        self.raw_tools: List[Dict[str, Any]] = []
        self.server_info: Optional[Dict[str, Any]] = None

    async def close(self) -> None:
        """Close this server's AsyncExitStack safely."""
        if self.exit_stack is not None:
            try:
                await self.exit_stack.aclose()
            except BaseException:
                pass
            finally:
                self.exit_stack = None
        self.session = None
        if self.status == "connected":
            self.status = "disconnected"


class MultiMCPManager:
    """Central manager coordinating multiple stdio and Streamable HTTP MCP servers."""

    def __init__(
        self,
        server_configs: Optional[List[Dict[str, Any]]] = None,
        connect_timeout: float = MCP_CONNECT_TIMEOUT_SECONDS,
        tool_timeout: float = MCP_TOOL_TIMEOUT_SECONDS,
        include_github: bool = True,
    ):
        self.server_configs = (
            [dict(c) for c in server_configs]
            if server_configs is not None
            else get_default_mcp_servers(include_github=include_github)
        )
        self.connect_timeout = connect_timeout
        self.tool_timeout = tool_timeout

        self._connections: Dict[str, _ServerConnection] = {
            cfg["name"]: _ServerConnection(cfg) for cfg in self.server_configs
        }
        # Registry keyed by registered tool name (unprefixed if unique, <server>__<tool> on collision)
        self._tool_registry: Dict[str, Dict[str, Any]] = {}
        # Lookup alias <server>__<original_name> -> registered tool name
        self._qualified_aliases: Dict[str, str] = {}
        self._is_connected: bool = False

    @property
    def is_connected(self) -> bool:
        """True if manager has connected and at least one server is connected."""
        return self._is_connected and any(
            conn.status == "connected" for conn in self._connections.values()
        )

    async def connect(self) -> List[Dict[str, Any]]:
        """Connect to all configured servers independently and build unified tool registry."""
        await self.disconnect()

        for cfg in self.server_configs:
            conn = self._connections[cfg["name"]]
            await self._connect_single_server(conn)

        self._rebuild_registry()
        self._is_connected = any(c.status == "connected" for c in self._connections.values())
        return self.get_server_statuses()

    async def _connect_single_server(self, conn: _ServerConnection) -> None:
        """Connect to one MCP server with independent error & timeout handling."""
        cfg = conn.config
        conn.error_message = None
        conn.raw_tools = []
        conn.server_info = None

        if cfg.get("enabled") is False:
            conn.status = "disabled"
            conn.error_message = "Server disabled in configuration."
            return

        # Optional auth-gated server (e.g. GitHub MCP)
        headers: Dict[str, str] = dict(cfg.get("headers") or {})
        if cfg.get("requires_auth"):
            token = cfg.get("auth_token") or get_github_token()
            if not token:
                env_hint = cfg.get("auth_env_var", "GITHUB_TOKEN")
                conn.status = "not_configured"
                conn.error_message = f"Optional server skipped: environment variable {env_hint} is not set."
                return
            headers.setdefault("Authorization", f"Bearer {token}")

        exit_stack = AsyncExitStack()
        conn.exit_stack = exit_stack

        try:
            async def _do_connect() -> None:
                if conn.transport == "stdio":
                    command = cfg.get("command") or sys.executable
                    args = cfg.get("args") or (
                        ["-m", cfg["module"]] if cfg.get("module") else []
                    )
                    cwd = cfg.get("cwd") or str(PROJECT_ROOT)
                    env = cfg.get("env") or dict(os.environ)
                    params = StdioServerParameters(
                        command=command,
                        args=args,
                        cwd=cwd,
                        env=env,
                    )
                    read_stream, write_stream = await exit_stack.enter_async_context(
                        stdio_client(params)
                    )
                elif conn.transport in ("streamable-http", "http"):
                    url = cfg.get("url")
                    if not url:
                        raise ValueError(f"Server '{conn.name}' missing 'url' for streamable-http transport.")
                    http_timeout = httpx2.Timeout(self.connect_timeout, read=max(self.tool_timeout, 60.0))
                    http_client = create_mcp_http_client(
                        headers=headers or None,
                        timeout=http_timeout,
                    )
                    await exit_stack.enter_async_context(http_client)
                    read_stream, write_stream = await exit_stack.enter_async_context(
                        streamable_http_client(url, http_client=http_client)
                    )
                else:
                    raise ValueError(f"Unsupported MCP transport '{conn.transport}' for server '{conn.name}'.")

                session = await exit_stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                init_result = await session.initialize()
                if getattr(init_result, "server_info", None):
                    si = init_result.server_info
                    conn.server_info = {
                        "name": getattr(si, "name", None),
                        "version": getattr(si, "version", None),
                    }

                list_result = await session.list_tools()
                discovered: List[Dict[str, Any]] = []
                for tool in list_result.tools:
                    schema = getattr(tool, "input_schema", None)
                    if schema is None:
                        schema = getattr(tool, "inputSchema", None)
                    discovered.append(
                        {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": schema if isinstance(schema, dict) else {},
                        }
                    )

                conn.session = session
                conn.raw_tools = discovered
                conn.status = "connected"

            await asyncio.wait_for(_do_connect(), timeout=self.connect_timeout)

        except asyncio.TimeoutError:
            await conn.close()
            conn.status = "error"
            conn.error_message = f"Connection timed out after {self.connect_timeout:.1f}s."
        except BaseException as e:
            await conn.close()
            conn.status = "error"
            conn.error_message = _sanitize_error_message(self._format_exception(e))

    @staticmethod
    def _format_exception(exc: BaseException) -> str:
        """Extract a concise human-readable message from nested ExceptionGroups."""
        if isinstance(exc, BaseExceptionGroup) and exc.exceptions:
            parts = [MultiMCPManager._format_exception(sub) for sub in exc.exceptions]
            return "; ".join(dict.fromkeys(parts))
        return f"{type(exc).__name__}: {exc}"

    def _rebuild_registry(self) -> None:
        """Build unified tool registry and disambiguate duplicate tool names safely."""
        self._tool_registry.clear()
        self._qualified_aliases.clear()

        name_counts: Dict[str, int] = {}
        for conn in self._connections.values():
            if conn.status != "connected":
                continue
            for tool in conn.raw_tools:
                orig_name = tool["name"]
                name_counts[orig_name] = name_counts.get(orig_name, 0) + 1

        for conn in self._connections.values():
            if conn.status != "connected":
                continue
            for tool in conn.raw_tools:
                orig_name = tool["name"]
                qualified_name = f"{conn.name}__{orig_name}"
                is_duplicate = name_counts.get(orig_name, 0) > 1
                registered_name = qualified_name if is_duplicate else orig_name

                entry = {
                    "name": registered_name,
                    "original_name": orig_name,
                    "qualified_name": qualified_name,
                    "is_namespaced": is_duplicate,
                    "server_name": conn.name,
                    "server_display_name": conn.display_name,
                    "transport": conn.transport,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {}),
                }
                self._tool_registry[registered_name] = entry
                self._qualified_aliases[qualified_name] = registered_name

    async def discover_tools(self) -> List[Dict[str, Any]]:
        """Refresh tool discovery via list_tools() across all connected servers."""
        for conn in self._connections.values():
            if conn.status == "connected" and conn.session is not None:
                try:
                    list_result = await asyncio.wait_for(
                        conn.session.list_tools(),
                        timeout=self.tool_timeout,
                    )
                    refreshed: List[Dict[str, Any]] = []
                    for tool in list_result.tools:
                        schema = getattr(tool, "input_schema", None)
                        if schema is None:
                            schema = getattr(tool, "inputSchema", None)
                        refreshed.append(
                            {
                                "name": tool.name,
                                "description": tool.description or "",
                                "parameters": schema if isinstance(schema, dict) else {},
                            }
                        )
                    conn.raw_tools = refreshed
                except Exception as e:
                    conn.status = "error"
                    conn.error_message = _sanitize_error_message(f"Discovery failed: {e}")
        self._rebuild_registry()
        return self.get_tool_definitions()

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Return combined tool definitions from all connected MCP servers."""
        return [dict(entry) for entry in self._tool_registry.values()]

    def get_tools_by_server(self) -> Dict[str, List[Dict[str, Any]]]:
        """Group discovered tools by their owning server name."""
        grouped: Dict[str, List[Dict[str, Any]]] = {
            name: [] for name in self._connections
        }
        for entry in self._tool_registry.values():
            grouped.setdefault(entry["server_name"], []).append(dict(entry))
        return grouped

    def get_tool_metadata(self, name: str) -> Optional[Dict[str, Any]]:
        """Return server/transport metadata for a registered or qualified tool name."""
        resolved_key = self._qualified_aliases.get(name, name)
        entry = self._tool_registry.get(resolved_key)
        return dict(entry) if entry else None

    def get_server_statuses(self) -> List[Dict[str, Any]]:
        """Return connection status and discovered tool counts for every configured server."""
        tools_by_server = self.get_tools_by_server()
        statuses: List[Dict[str, Any]] = []
        for conn in self._connections.values():
            server_tools = tools_by_server.get(conn.name, [])
            statuses.append(
                {
                    "name": conn.name,
                    "display_name": conn.display_name,
                    "transport": conn.transport,
                    "endpoint": conn.endpoint,
                    "status": conn.status,
                    "optional": conn.optional,
                    "tool_count": len(server_tools),
                    "tools": [t["name"] for t in server_tools],
                    "server_info": conn.server_info,
                    "error_message": conn.error_message,
                    "description": conn.description,
                }
            )
        return statuses

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Route a tool invocation to the owning MCP server and return parsed result."""
        if not self._is_connected:
            raise RuntimeError("MultiMCPManager has no active MCP server connections.")

        resolved_key = self._qualified_aliases.get(name, name)
        entry = self._tool_registry.get(resolved_key)
        if not entry:
            return {
                "status": "error",
                "error_type": "UnknownToolError",
                "message": (
                    f"Tool '{name}' is not registered on any connected MCP server. "
                    f"Available tools: {list(self._tool_registry.keys())}"
                ),
            }

        server_name = entry["server_name"]
        original_name = entry["original_name"]
        conn = self._connections.get(server_name)
        if not conn or conn.status != "connected" or conn.session is None:
            return {
                "status": "error",
                "error_type": "ServerUnavailableError",
                "server_name": server_name,
                "message": f"Server '{server_name}' owning tool '{name}' is not connected.",
            }

        args = arguments or {}
        try:
            call_result = await asyncio.wait_for(
                conn.session.call_tool(name=original_name, arguments=args),
                timeout=self.tool_timeout,
            )
        except asyncio.TimeoutError:
            return {
                "status": "error",
                "error_type": "MCPTimeoutError",
                "server_name": server_name,
                "message": f"Tool '{original_name}' on server '{server_name}' timed out after {self.tool_timeout:.1f}s.",
            }
        except Exception as e:
            return {
                "status": "error",
                "error_type": "MCPInvocationError",
                "server_name": server_name,
                "message": _sanitize_error_message(
                    f"Exception while invoking '{original_name}' on '{server_name}': {e}"
                ),
            }

        is_tool_error = bool(
            getattr(call_result, "is_error", False) or getattr(call_result, "isError", False)
        )

        if not call_result.content:
            return {
                "status": "error" if is_tool_error else "success",
                "message": "Tool executed with empty output.",
            }

        raw_parts: List[str] = []
        for block in call_result.content:
            if hasattr(block, "text") and block.text:
                raw_parts.append(block.text)
            elif hasattr(block, "data"):
                raw_parts.append(str(block.data))
        raw_text = "\n".join(raw_parts).strip()

        parsed: Dict[str, Any]
        try:
            loaded = json.loads(raw_text)
            if isinstance(loaded, dict):
                parsed = loaded
            else:
                parsed = {"status": "success", "data": loaded}
        except json.JSONDecodeError:
            parsed = {
                "status": "error" if is_tool_error else "success",
                "raw_output": raw_text,
            }

        if is_tool_error and parsed.get("status") != "error":
            parsed["status"] = "error"
            parsed.setdefault("error_type", "MCPToolError")
            parsed.setdefault("message", raw_text or "Tool returned an error flag.")
        elif not is_tool_error and "status" not in parsed:
            parsed["status"] = "success"

        return parsed

    async def disconnect(self) -> None:
        """Close all managed MCP server sessions cleanly."""
        for conn in reversed(list(self._connections.values())):
            await conn.close()
        self._tool_registry.clear()
        self._qualified_aliases.clear()
        self._is_connected = False

    async def __aenter__(self) -> "MultiMCPManager":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()
