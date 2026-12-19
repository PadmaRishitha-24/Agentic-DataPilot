"""Sandboxed Filesystem MCP Server for Agentic DataPilot.

Exposes safe report file operations over Streamable HTTP transport:
- list_files: List files inside `generated_reports/`.
- read_file: Read text content of a report inside `generated_reports/`.
- write_file: Write report content inside `generated_reports/` with overwrite protection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server.mcpserver import MCPServer

from config import (
    FILESYSTEM_MCP_HOST,
    FILESYSTEM_MCP_PATH,
    FILESYSTEM_MCP_PORT,
    GENERATED_REPORTS_DIR,
)
from tools.filesystem_tools import (
    get_reports_root,
    list_files as list_files_fn,
    read_file as read_file_fn,
    write_file as write_file_fn,
)


def create_filesystem_server(reports_dir: Optional[Path] = None) -> MCPServer:
    """Create and configure the sandboxed Filesystem MCPServer instance."""
    sandbox_root = get_reports_root(reports_dir)

    server = MCPServer(
        name="AgenticDataPilotFilesystemServer",
        version="1.0.0",
        instructions=(
            f"Provides sandboxed file listing, reading, and report writing strictly inside "
            f"the '{sandbox_root.name}/' directory. Paths outside this folder are blocked, and "
            f"overwriting existing files requires explicit confirmation."
        ),
    )

    @server.tool(
        name="list_files",
        description=(
            "List saved report files inside the sandboxed generated_reports/ directory. "
            "Optionally filter by a relative subdirectory or glob pattern (e.g. '*.md')."
        ),
    )
    def list_files(
        subdir: Optional[str] = None,
        pattern: Optional[str] = None,
    ) -> str:
        """List files inside generated_reports/."""
        result = list_files_fn(subdir=subdir, pattern=pattern, base_dir=sandbox_root)
        return json.dumps(result, indent=2)

    @server.tool(
        name="read_file",
        description=(
            "Read the UTF-8 contents of a report file inside the sandboxed generated_reports/ directory. "
            "Provide a relative filename such as 'October_Report.md'."
        ),
    )
    def read_file(filename: str) -> str:
        """Read a file from generated_reports/."""
        result = read_file_fn(filename=filename, base_dir=sandbox_root)
        return json.dumps(result, indent=2)

    @server.tool(
        name="write_file",
        description=(
            "Create or save a report file inside the sandboxed generated_reports/ directory "
            "(for example filename='October_Report.md'). Existing files are protected from "
            "accidental overwrites unless both overwrite=True and confirmed=True."
        ),
    )
    def write_file(
        filename: str,
        content: str,
        overwrite: bool = False,
        confirmed: bool = False,
    ) -> str:
        """Write a file inside generated_reports/ with overwrite protection."""
        result = write_file_fn(
            filename=filename,
            content=content,
            overwrite=overwrite,
            confirmed=confirmed,
            base_dir=sandbox_root,
        )
        return json.dumps(result, indent=2)

    return server


def main() -> None:
    """Run the Filesystem MCP Server over Streamable HTTP (default) or stdio."""
    parser = argparse.ArgumentParser(description="Agentic DataPilot Filesystem MCP Server")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "stdio"],
        default="streamable-http",
        help="MCP transport protocol (default: streamable-http).",
    )
    parser.add_argument("--host", default=FILESYSTEM_MCP_HOST, help="Bind host for HTTP server.")
    parser.add_argument("--port", type=int, default=FILESYSTEM_MCP_PORT, help="Bind port for HTTP server.")
    parser.add_argument("--path", default=FILESYSTEM_MCP_PATH, help="Streamable HTTP endpoint path.")
    parser.add_argument(
        "--reports-dir",
        default=str(GENERATED_REPORTS_DIR),
        help="Dedicated directory for generated reports.",
    )
    args = parser.parse_args()

    reports_path = Path(args.reports_dir).resolve()
    mcp_server = create_filesystem_server(reports_dir=reports_path)

    if args.transport == "stdio":
        mcp_server.run(transport="stdio")
    else:
        mcp_server.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            streamable_http_path=args.path,
        )


if __name__ == "__main__":
    main()
