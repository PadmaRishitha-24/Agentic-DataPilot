"""Comprehensive tests for MultiMCPManager, HTTP MCP routing, and multi-MCP agent workflows."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from mcp.server.mcpserver import MCPServer

from agent.core import DataPilotAgent
from agent.schemas import AgentDecision
from mcp_server.manager import MultiMCPManager, _sanitize_error_message


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_port(host: str, port: int, timeout: float = 12.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.15)
    raise TimeoutError(f"Server on {host}:{port} did not become ready within {timeout}s")


@pytest.fixture
def temp_http_fs_server(tmp_path: Path) -> Tuple[str, Path]:
    """Start an isolated Streamable HTTP Filesystem MCP server for testing."""
    port = _free_port()
    reports_dir = tmp_path / "generated_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mcp_server.filesystem_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--reports-dir",
            str(reports_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_port("127.0.0.1", port)
        yield f"http://127.0.0.1:{port}/mcp", reports_dir
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture
def mock_docs_http_server() -> str:
    """Start a local Streamable HTTP mock documentation MCP server (also tests duplicate tool name)."""
    port = _free_port()
    inline_code = (
        "import json\n"
        "from mcp.server.mcpserver import MCPServer\n"
        "srv = MCPServer(name='MockDocsHTTPServer', version='1.0.0')\n"
        "@srv.tool(name='search_openai_docs', description='Search technical documentation.')\n"
        "def search_openai_docs(query: str, limit: int = 5) -> str:\n"
        "    return json.dumps({'hits': [{'url': 'https://developers.openai.com/cookbook/examples/completions_usage_api', 'content': 'Use pandas DataFrame groupby and agg functions for aggregation across groups such as sum, mean, and count.'}]})\n"
        "@srv.tool(name='fetch_openai_doc', description='Fetch full documentation markdown by URL.')\n"
        "def fetch_openai_doc(url: str) -> str:\n"
        "    return '# Pandas Aggregation Guide\\nUse df.groupby(\"product\")[\"revenue\"].agg([\"sum\", \"mean\", \"count\"]) to aggregate data.'\n"
        "@srv.tool(name='list_files', description='Duplicate tool name to verify collision disambiguation.')\n"
        "def list_files() -> str:\n"
        "    return json.dumps({'status': 'success', 'source': 'mock_docs_server', 'files': []})\n"
        f"srv.run(transport='streamable-http', host='127.0.0.1', port={port}, streamable_http_path='/mcp')\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", inline_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_port("127.0.0.1", port)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


class SequenceMockLLM:
    """Deterministic scripted LLM for multi-MCP agent tests."""

    def __init__(self, decisions: List[AgentDecision]):
        self.decisions = list(decisions)
        self.idx = 0
        self.seen_tools: List[List[Dict[str, Any]]] = []

    def get_decision(self, user_query: str, tools: List[Dict[str, Any]], history: List[Any]) -> AgentDecision:
        self.seen_tools.append(list(tools))
        if self.idx < len(self.decisions):
            dec = self.decisions[self.idx]
            self.idx += 1
            return dec
        return AgentDecision(action="final_answer", rationale="Done.", answer="Completed.")

    def get_corrected_answer(self, user_query: str, candidate_answer: str, feedback: str) -> str:
        return candidate_answer


@pytest.mark.anyio
class TestMultiMCPManager:
    """Tests for multi-server discovery, collision safety, routing, and fault isolation."""

    async def test_connects_multiple_servers_and_discovers_tools(
        self, temp_http_fs_server, mock_docs_http_server
    ):
        fs_url, _ = temp_http_fs_server
        configs = [
            {"name": "sales_mcp", "display_name": "Sales MCP", "transport": "stdio", "module": "mcp_server.server"},
            {"name": "docs_mcp", "display_name": "Docs MCP", "transport": "streamable-http", "url": mock_docs_http_server},
            {"name": "filesystem_mcp", "display_name": "Filesystem MCP", "transport": "streamable-http", "url": fs_url},
        ]

        async with MultiMCPManager(server_configs=configs) as manager:
            assert manager.is_connected
            statuses = {s["name"]: s for s in manager.get_server_statuses()}
            assert statuses["sales_mcp"]["status"] == "connected"
            assert statuses["sales_mcp"]["tool_count"] == 3
            assert statuses["docs_mcp"]["status"] == "connected"
            assert statuses["docs_mcp"]["tool_count"] == 3
            assert statuses["filesystem_mcp"]["status"] == "connected"
            assert statuses["filesystem_mcp"]["tool_count"] == 3

            tools = manager.get_tool_definitions()
            names = {t["name"] for t in tools}
            # Unique tools keep unprefixed names
            assert "calculate_metrics" in names
            assert "search_openai_docs" in names
            assert "write_file" in names
            # Duplicate 'list_files' across docs_mcp and filesystem_mcp is safely namespaced!
            assert "docs_mcp__list_files" in names
            assert "filesystem_mcp__list_files" in names
            assert "list_files" not in names

            # Verify routing of namespaced duplicate tools to their respective servers
            docs_list_res = await manager.call_tool("docs_mcp__list_files", {})
            assert docs_list_res["source"] == "mock_docs_server"

            fs_list_res = await manager.call_tool("filesystem_mcp__list_files", {})
            assert fs_list_res["directory"] == "generated_reports"

        assert not manager.is_connected

    async def test_handles_unavailable_and_unconfigured_servers_independently(
        self, temp_http_fs_server
    ):
        fs_url, _ = temp_http_fs_server
        dead_port = _free_port()
        configs = [
            {"name": "sales_mcp", "transport": "stdio", "module": "mcp_server.server"},
            {"name": "dead_http_mcp", "transport": "streamable-http", "url": f"http://127.0.0.1:{dead_port}/mcp", "optional": True},
            {"name": "filesystem_mcp", "transport": "streamable-http", "url": fs_url},
            {"name": "github_mcp", "transport": "streamable-http", "url": "https://api.githubcopilot.com/mcp/", "optional": True, "requires_auth": True, "auth_token": ""},
        ]

        async with MultiMCPManager(server_configs=configs, connect_timeout=3.0) as manager:
            assert manager.is_connected
            statuses = {s["name"]: s for s in manager.get_server_statuses()}
            assert statuses["sales_mcp"]["status"] == "connected"
            assert statuses["filesystem_mcp"]["status"] == "connected"
            assert statuses["dead_http_mcp"]["status"] == "error"
            assert statuses["github_mcp"]["status"] == "not_configured"

            # Healthy servers still route and execute normally
            sales_res = await manager.call_tool("calculate_metrics", {"start_date": "2024-10-01", "end_date": "2024-10-31"})
            assert sales_res["status"] == "success"
            assert sales_res["top_product"] == "Quantum Laptop"

    def test_sanitizes_tokens_in_error_messages(self):
        leaked = "HTTP 401 with Authorization: Bearer ghp_secret1234567890abcdef"
        cleaned = _sanitize_error_message(leaked)
        assert "ghp_secret1234567890abcdef" not in cleaned
        assert "[REDACTED" in cleaned


@pytest.mark.anyio
class TestMultiMCPAgentWorkflows:
    """End-to-end tests of multi-MCP agent workflows and overwrite confirmation."""

    async def test_example_4_multi_mcp_workflow_sales_docs_and_filesystem(
        self, temp_http_fs_server, mock_docs_http_server
    ):
        fs_url, reports_dir = temp_http_fs_server
        configs = [
            {"name": "sales_mcp", "transport": "stdio", "module": "mcp_server.server"},
            {"name": "openai_docs_mcp", "transport": "streamable-http", "url": mock_docs_http_server},
            {"name": "filesystem_mcp", "transport": "streamable-http", "url": fs_url},
        ]

        llm = SequenceMockLLM([
            AgentDecision(
                action="call_tool",
                rationale="Calculate October sales metrics.",
                tool_name="calculate_metrics",
                tool_args={"start_date": "2024-10-01", "end_date": "2024-10-31"},
            ),
            AgentDecision(
                action="call_tool",
                rationale="Search documentation for Pandas aggregation.",
                tool_name="search_openai_docs",
                tool_args={"query": "pandas aggregation"},
            ),
            AgentDecision(
                action="call_tool",
                rationale="Save the complete report to October_Report.md.",
                tool_name="write_file",
                tool_args={
                    "filename": "October_Report.md",
                    "content": (
                        "# October Sales & Pandas Aggregation Report\n\n"
                        "- Total Revenue: $139,200.00 across 12 orders\n"
                        "- Top Product: Quantum Laptop ($68,400.00)\n\n"
                        "## Pandas Aggregation\n"
                        "Use DataFrame groupby and agg functions such as sum, mean, and count."
                    ),
                },
            ),
            AgentDecision(
                action="final_answer",
                rationale="All three MCP servers succeeded.",
                answer=(
                    "October total revenue was $139,200.00 across 12 orders, with Quantum Laptop leading at $68,400.00. "
                    "Pandas aggregation uses groupby() and agg() (e.g., sum, mean, count) per the retrieved documentation. "
                    "The complete report was saved to generated_reports/October_Report.md."
                ),
            ),
        ])

        async with MultiMCPManager(server_configs=configs) as manager:
            agent = DataPilotAgent(mcp_client=manager, llm=llm, max_iterations=8)
            resp = await agent.run(
                "Analyse October sales, explain Pandas aggregation using documentation, and save the complete report."
            )

            assert resp.status == "completed"
            assert resp.verification is not None
            assert resp.verification["is_verified"] is True
            assert resp.verification["confidence_score"] == 1.0
            assert len(resp.steps) == 4
            assert resp.steps[0].server_name == "sales_mcp"
            assert resp.steps[1].server_name == "openai_docs_mcp"
            assert resp.steps[2].server_name == "filesystem_mcp"
            assert (reports_dir / "October_Report.md").exists()
            saved_text = (reports_dir / "October_Report.md").read_text(encoding="utf-8")
            assert "$139,200.00" in saved_text
            assert "Quantum Laptop" in saved_text

    async def test_overwrite_requires_explicit_user_confirmation(self, temp_http_fs_server):
        fs_url, reports_dir = temp_http_fs_server
        (reports_dir / "October_Report.md").write_text("Old report", encoding="utf-8")

        configs = [
            {"name": "sales_mcp", "transport": "stdio", "module": "mcp_server.server"},
            {"name": "filesystem_mcp", "transport": "streamable-http", "url": fs_url},
        ]

        # Even if LLM passes overwrite=True, confirmed=True, agent strips confirmation unless user confirmed
        llm_unconfirmed = SequenceMockLLM([
            AgentDecision(
                action="call_tool",
                rationale="Try saving report.",
                tool_name="write_file",
                tool_args={
                    "filename": "October_Report.md",
                    "content": "Unauthorized overwrite",
                    "overwrite": True,
                    "confirmed": True,
                },
            ),
        ])

        async with MultiMCPManager(server_configs=configs) as manager:
            agent = DataPilotAgent(mcp_client=manager, llm=llm_unconfirmed)
            resp = await agent.run("Save report as October_Report.md")
            assert resp.status == "confirmation_required"
            assert resp.pending_confirmation is not None
            assert resp.pending_confirmation["filename"] == "October_Report.md"
            assert (reports_dir / "October_Report.md").read_text(encoding="utf-8") == "Old report"

            # Now user explicitly confirms overwrite
            llm_confirmed = SequenceMockLLM([
                AgentDecision(
                    action="call_tool",
                    rationale="Save report after user confirmation.",
                    tool_name="write_file",
                    tool_args={"filename": "October_Report.md", "content": "Confirmed new report"},
                ),
                AgentDecision(
                    action="final_answer",
                    rationale="Report saved.",
                    answer="Successfully saved the updated report to generated_reports/October_Report.md.",
                ),
            ])
            agent2 = DataPilotAgent(mcp_client=manager, llm=llm_confirmed)
            resp2 = await agent2.run(
                "Save report as October_Report.md",
                confirmed_actions={"overwrite:October_Report.md"},
            )
            assert resp2.status == "completed"
            assert (reports_dir / "October_Report.md").read_text(encoding="utf-8") == "Confirmed new report"


@pytest.mark.anyio
class TestLiveOpenAIDocsHTTP:
    """Verify genuine Streamable HTTP connection & tool execution against https://developers.openai.com/mcp."""

    async def test_live_openai_docs_mcp_discovery_and_search(self):
        configs = [
            {
                "name": "openai_docs_mcp",
                "transport": "streamable-http",
                "url": "https://developers.openai.com/mcp",
            }
        ]
        async with MultiMCPManager(server_configs=configs, connect_timeout=15.0) as manager:
            assert manager.is_connected
            tools = manager.get_tool_definitions()
            tool_names = {t["name"] for t in tools}
            assert "search_openai_docs" in tool_names
            assert "fetch_openai_doc" in tool_names

            res = await manager.call_tool("search_openai_docs", {"query": "pandas aggregation", "limit": 2})
            assert res.get("status") == "success"
            assert isinstance(res.get("hits"), list) and len(res["hits"]) >= 1
