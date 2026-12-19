"""Headless Streamlit UI smoke tests for Agentic DataPilot."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_renders_multi_mcp_sections():
    """Verify app.py renders cleanly with Multi-MCP connections, tools, and scenarios."""
    sample_statuses = [
        {
            "name": "sales_mcp",
            "display_name": "Sales Analytics MCP",
            "transport": "stdio",
            "endpoint": "python -m mcp_server.server",
            "status": "connected",
            "tool_count": 3,
            "tools": ["get_sales_data", "calculate_metrics", "compare_periods"],
            "error_message": None,
        },
        {
            "name": "openai_docs_mcp",
            "display_name": "OpenAI Documentation MCP",
            "transport": "streamable-http",
            "endpoint": "https://developers.openai.com/mcp",
            "status": "connected",
            "tool_count": 5,
            "tools": ["search_openai_docs", "fetch_openai_doc"],
            "error_message": None,
        },
        {
            "name": "filesystem_mcp",
            "display_name": "Filesystem Reports MCP",
            "transport": "streamable-http",
            "endpoint": "http://127.0.0.1:8001/mcp",
            "status": "connected",
            "tool_count": 3,
            "tools": ["list_files", "read_file", "write_file"],
            "error_message": None,
        },
    ]
    sample_tools_by_server = {
        "sales_mcp": [{"name": "calculate_metrics", "description": "Calc sales metrics", "parameters": {"properties": {}}}],
        "openai_docs_mcp": [{"name": "search_openai_docs", "description": "Search docs", "parameters": {"properties": {}}}],
        "filesystem_mcp": [{"name": "write_file", "description": "Write report", "parameters": {"properties": {}}}],
    }

    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.session_state["mcp_statuses"] = sample_statuses
    at.session_state["mcp_tools_by_server"] = sample_tools_by_server
    at.session_state["discovered_tools"] = [
        t for lst in sample_tools_by_server.values() for t in lst
    ]
    at.session_state["mcp_discovery_error"] = None

    at.run()
    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert any("MCP server connections" in s for s in subheaders)
    button_labels = [b.label for b in at.button]
    assert any("Example 4: Full multi-MCP" in lbl for lbl in button_labels)
