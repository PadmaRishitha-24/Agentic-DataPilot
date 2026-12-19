"""Automated tests for the sandboxed Filesystem MCP Server over Streamable HTTP."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from tools.filesystem_tools import list_files, read_file, write_file


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_port(host: str, port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.15)
    raise TimeoutError(f"Filesystem MCP server did not start on {host}:{port} within {timeout}s")


@pytest.fixture
def fs_http_server(tmp_path: Path) -> Tuple[str, Path]:
    """Launch a real Filesystem MCP server subprocess over Streamable HTTP."""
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
        _wait_for_port("127.0.0.1", port, timeout=12.0)
        yield f"http://127.0.0.1:{port}/mcp", reports_dir
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


class TestFilesystemSecurityAndTools:
    """Unit tests for sandboxed filesystem operations and security boundaries."""

    def test_write_list_and_read_report(self, tmp_path: Path):
        reports_dir = tmp_path / "generated_reports"
        w_res = write_file("October_Report.md", "# October Report\nRevenue: $139,200.00", base_dir=reports_dir)
        assert w_res["status"] == "success"
        assert w_res["action"] == "created"
        assert (reports_dir / "October_Report.md").exists()

        l_res = list_files(base_dir=reports_dir)
        assert l_res["status"] == "success"
        assert l_res["total_files"] == 1
        assert l_res["files"][0]["name"] == "October_Report.md"

        r_res = read_file("October_Report.md", base_dir=reports_dir)
        assert r_res["status"] == "success"
        assert "139,200.00" in r_res["content"]

    def test_prevents_path_traversal_and_absolute_paths(self, tmp_path: Path):
        reports_dir = tmp_path / "generated_reports"
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("TOP SECRET", encoding="utf-8")

        for bad_path in [
            "../secret.txt",
            "../../etc/passwd",
            "nested/../../secret.txt",
            str(outside_file),
            "/etc/passwd",
            "C:\\Windows\\win.ini",
            "bad\x00file.md",
        ]:
            r_res = read_file(bad_path, base_dir=reports_dir)
            assert r_res["status"] == "error"
            assert r_res["error_type"] == "SecurityError"

            w_res = write_file(bad_path, "malicious", base_dir=reports_dir)
            assert w_res["status"] == "error"
            assert w_res["error_type"] == "SecurityError"

        assert outside_file.read_text(encoding="utf-8") == "TOP SECRET"

    def test_blocks_executable_extensions(self, tmp_path: Path):
        reports_dir = tmp_path / "generated_reports"
        res = write_file("payload.py", "print('oops')", base_dir=reports_dir)
        assert res["status"] == "error"
        assert res["error_type"] == "SecurityError"

    def test_protects_existing_files_from_accidental_overwrite(self, tmp_path: Path):
        reports_dir = tmp_path / "generated_reports"
        write_file("October_Report.md", "Original content", base_dir=reports_dir)

        # Without overwrite=True
        res1 = write_file("October_Report.md", "New content", base_dir=reports_dir)
        assert res1["status"] == "error"
        assert res1["error_type"] == "ConfirmationRequired"
        assert res1["requires_confirmation"] is True

        # With overwrite=True but confirmed=False (LLM cannot self-confirm)
        res2 = write_file("October_Report.md", "New content", overwrite=True, confirmed=False, base_dir=reports_dir)
        assert res2["status"] == "error"
        assert res2["requires_confirmation"] is True
        assert (reports_dir / "October_Report.md").read_text(encoding="utf-8") == "Original content"

        # With explicit overwrite=True AND confirmed=True
        res3 = write_file("October_Report.md", "Confirmed update", overwrite=True, confirmed=True, base_dir=reports_dir)
        assert res3["status"] == "success"
        assert res3["action"] == "overwritten"
        assert (reports_dir / "October_Report.md").read_text(encoding="utf-8") == "Confirmed update"


@pytest.mark.anyio
class TestFilesystemMCPStreamableHTTP:
    """End-to-end Streamable HTTP protocol tests for Filesystem MCP Server."""

    async def test_streamable_http_discover_write_list_read_and_security(self, fs_http_server):
        import json

        url, reports_dir = fs_http_server
        async with streamable_http_client(url) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_res = await session.list_tools()
                names = {t.name for t in tools_res.tools}
                assert {"list_files", "read_file", "write_file"}.issubset(names)

                # Write report over Streamable HTTP
                write_res = await session.call_tool(
                    "write_file",
                    {"filename": "Test_HTTP_Report.md", "content": "# Report\nTotal: $139,200.00"},
                )
                write_data = json.loads(write_res.content[0].text)
                assert write_data["status"] == "success"
                assert (reports_dir / "Test_HTTP_Report.md").exists()

                # List files over Streamable HTTP
                list_res = await session.call_tool("list_files", {})
                list_data = json.loads(list_res.content[0].text)
                assert list_data["total_files"] == 1
                assert list_data["files"][0]["name"] == "Test_HTTP_Report.md"

                # Read file over Streamable HTTP
                read_res = await session.call_tool("read_file", {"filename": "Test_HTTP_Report.md"})
                read_data = json.loads(read_res.content[0].text)
                assert read_data["status"] == "success"
                assert "$139,200.00" in read_data["content"]

                # Security check over Streamable HTTP
                bad_res = await session.call_tool("read_file", {"filename": "../pyproject.toml"})
                bad_data = json.loads(bad_res.content[0].text)
                assert bad_data["status"] == "error"
                assert bad_data["error_type"] == "SecurityError"

                # Overwrite protection over Streamable HTTP
                ow_res = await session.call_tool(
                    "write_file",
                    {"filename": "Test_HTTP_Report.md", "content": "Overwrite attempt", "overwrite": True},
                )
                ow_data = json.loads(ow_res.content[0].text)
                assert ow_data["status"] == "error"
                assert ow_data["requires_confirmation"] is True
