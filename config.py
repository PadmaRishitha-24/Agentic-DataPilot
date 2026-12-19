"""Configuration settings for Agentic DataPilot."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_CSV_PATH = DATA_DIR / "sales_data.csv"
SALES_DATA_PATH = DEFAULT_CSV_PATH
GENERATED_REPORTS_DIR = Path(
    os.getenv("GENERATED_REPORTS_DIR", str(BASE_DIR / "generated_reports"))
).resolve()

# Local Ollama Settings (100% local LLM inference)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "90.0"))

# Agent Execution Limits
MAX_AGENT_ITERATIONS = int(os.getenv("MAX_AGENT_ITERATIONS", "8"))
MAX_CORRECTION_ATTEMPTS = int(os.getenv("MAX_CORRECTION_ATTEMPTS", "1"))

# MCP Settings
MCP_SERVER_MODULE = "mcp_server.server"
FILESYSTEM_MCP_MODULE = "mcp_server.filesystem_server"

FILESYSTEM_MCP_HOST = os.getenv("FILESYSTEM_MCP_HOST", "127.0.0.1")
FILESYSTEM_MCP_PORT = int(os.getenv("FILESYSTEM_MCP_PORT", "8001"))
FILESYSTEM_MCP_PATH = os.getenv("FILESYSTEM_MCP_PATH", "/mcp")
FILESYSTEM_MCP_URL = os.getenv(
    "FILESYSTEM_MCP_URL",
    f"http://{FILESYSTEM_MCP_HOST}:{FILESYSTEM_MCP_PORT}{FILESYSTEM_MCP_PATH}",
)

OPENAI_DOCS_MCP_URL = os.getenv("OPENAI_DOCS_MCP_URL", "https://developers.openai.com/mcp")
GITHUB_MCP_URL = os.getenv("GITHUB_MCP_URL", "https://api.githubcopilot.com/mcp/")
GITHUB_TOKEN_ENV_VARS = ("GITHUB_TOKEN", "GITHUB_PERSONAL_ACCESS_TOKEN")

MCP_CONNECT_TIMEOUT_SECONDS = float(os.getenv("MCP_CONNECT_TIMEOUT_SECONDS", "15.0"))
MCP_TOOL_TIMEOUT_SECONDS = float(os.getenv("MCP_TOOL_TIMEOUT_SECONDS", "30.0"))


def get_github_token() -> Optional[str]:
    """Read optional GitHub token from environment variables without logging/exposing it."""
    for var_name in GITHUB_TOKEN_ENV_VARS:
        val = os.getenv(var_name, "").strip()
        if val:
            return val
    return None


def get_default_mcp_servers(include_github: bool = True) -> List[Dict[str, Any]]:
    """Return clean server configuration entries for MultiMCPManager."""
    servers: List[Dict[str, Any]] = [
        {
            "name": "sales_mcp",
            "display_name": "Sales Analytics MCP",
            "transport": "stdio",
            "module": MCP_SERVER_MODULE,
            "optional": False,
            "description": "Local deterministic sales data and metrics tools.",
        },
        {
            "name": "openai_docs_mcp",
            "display_name": "OpenAI Documentation MCP",
            "transport": "streamable-http",
            "url": OPENAI_DOCS_MCP_URL,
            "optional": True,
            "description": "Official OpenAI developer documentation search & fetch over Streamable HTTP.",
        },
        {
            "name": "filesystem_mcp",
            "display_name": "Filesystem Reports MCP",
            "transport": "streamable-http",
            "url": FILESYSTEM_MCP_URL,
            "optional": True,
            "description": f"Sandboxed report file operations in {GENERATED_REPORTS_DIR.name}/ over Streamable HTTP.",
        },
    ]

    if include_github:
        token = get_github_token()
        servers.append(
            {
                "name": "github_mcp",
                "display_name": "GitHub MCP (Optional)",
                "transport": "streamable-http",
                "url": GITHUB_MCP_URL,
                "optional": True,
                "requires_auth": True,
                "auth_configured": bool(token),
                "auth_env_var": "GITHUB_TOKEN",
                "description": "Official GitHub MCP server over Streamable HTTP (requires GITHUB_TOKEN).",
            }
        )

    return servers
