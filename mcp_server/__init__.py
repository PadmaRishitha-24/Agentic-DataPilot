"""MCP server and multi-server manager package for Agentic DataPilot."""

from mcp_server.client import MCPClient
from mcp_server.manager import MultiMCPManager

__all__ = ["MCPClient", "MultiMCPManager"]
