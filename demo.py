"""End-to-End Multi-MCP Live Demonstration Runner for Agentic DataPilot.

Executes genuine multi-MCP server tool discovery and invocation across:
- Sales MCP (stdio)
- OpenAI Documentation MCP (Streamable HTTP)
- Filesystem MCP (Streamable HTTP, sandboxed to generated_reports/)
- Optional GitHub MCP (Streamable HTTP, if GITHUB_TOKEN is configured)

Orchestrated by the local Ollama LLM (llama3.2:latest) with deterministic
answer verification and grounding.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Line buffer stdout for real-time logs
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from agent.core import DataPilotAgent
from agent.llm import OllamaLLM
from mcp_server.manager import MultiMCPManager


async def run_scenario(
    agent: DataPilotAgent,
    query: str,
    scenario_title: str,
    transcript_lines: list,
) -> None:
    """Execute a single end-to-end query scenario and log results."""
    def log(msg: str = ""):
        print(msg)
        transcript_lines.append(msg)

    log("=" * 80)
    log(f"SCENARIO: {scenario_title}")
    log(f"USER QUERY: \"{query}\"")
    log("=" * 80)

    response = await agent.run(query)

    log(f"\nSTATUS: {response.status.upper()}")
    log(f"TOTAL ITERATIONS: {response.total_iterations}")

    log("\n--- MULTI-MCP EXECUTION TRACE ---")
    for step in response.steps:
        dec = step.decision
        log(f"\n[Step {step.step_number}] Action: {dec.action.upper()} | Status: {'FAILED' if step.is_error else 'SUCCESS'}")
        log(f"  Rationale: {dec.rationale}")
        if dec.action == "call_tool":
            log(f"  Server: {step.server_name} ({step.transport})")
            log(f"  Tool Name: {dec.tool_name}")
            log(f"  Tool Args: {dec.tool_args}")
            log(f"  Observation: {step.observation_summary}")

    log("\n--- VERIFICATION RESULT ---")
    if response.verification:
        ver = response.verification
        log(f"  Is Verified: {ver.get('is_verified')}")
        log(f"  Confidence Score: {ver.get('confidence_score')}")
        log(f"  Verified Claims: {ver.get('verified_claims')}")
        if ver.get("contradictions"):
            log(f"  Contradictions: {ver.get('contradictions')}")
        if ver.get("unsupported_claims"):
            log(f"  Unsupported Claims: {ver.get('unsupported_claims')}")
        log(f"  Explanation: {ver.get('explanation')}")
    else:
        log("  No verification record generated.")

    log("\n--- FINAL ANSWER ---")
    log(response.final_answer or response.clarification_needed or "No final answer produced.")
    log("\n" + "=" * 80 + "\n")


async def main():
    transcript: list[str] = [
        "# Agentic DataPilot: Multi-MCP End-to-End Live Demonstration Transcript",
        "**Environment:** Local Ollama (`llama3.2:latest`) + Multi-MCP (`stdio` + `streamable-http`)",
        "\n",
    ]

    print("Checking local Ollama status...")
    llm = OllamaLLM()
    if not llm.check_health():
        print("ERROR: Local Ollama daemon is not running on http://127.0.0.1:11434. Please start it with 'ollama serve'.")
        sys.exit(1)

    print("Connecting MultiMCPManager across Sales (stdio), OpenAI Docs (HTTP), and Filesystem (HTTP)...")
    async with MultiMCPManager() as manager:
        statuses = manager.get_server_statuses()
        print("MCP Server Connections:")
        transcript.append("### MCP Server Connections:")
        for s in statuses:
            line = f"- **{s['display_name']}** (`{s['transport']}`): `{s['status']}` — {s['tool_count']} tool(s)"
            print(f" {line}")
            transcript.append(line)

        tools = manager.get_tool_definitions()
        print(f"\nDiscovered {len(tools)} Total MCP Tools:")
        transcript.append(f"\n### Discovered MCP Tools ({len(tools)}):")
        for t in tools:
            t_line = f"- **[{t['server_name']}] `{t['name']}`**: {t['description'][:120]}"
            print(f" {t_line}")
            transcript.append(t_line)
        transcript.append("\n")

        agent = DataPilotAgent(mcp_client=manager, llm=llm)

        await run_scenario(
            agent=agent,
            query="Find October's total revenue and highest-revenue product.",
            scenario_title="Example 1: Sales Analysis (Sales MCP)",
            transcript_lines=transcript,
        )

        await run_scenario(
            agent=agent,
            query="Analyse October sales and save the report as October_Report.md.",
            scenario_title="Example 2: Save Sales Report (Sales MCP + Filesystem MCP)",
            transcript_lines=transcript,
        )

        await run_scenario(
            agent=agent,
            query="Explain Pandas aggregation using official technical documentation.",
            scenario_title="Example 3: Documentation Research (OpenAI Documentation MCP)",
            transcript_lines=transcript,
        )

        await run_scenario(
            agent=agent,
            query="Analyse October sales, explain Pandas aggregation using documentation, and save the complete report.",
            scenario_title="Example 4: Multi-MCP Workflow (Sales + Documentation + Filesystem)",
            transcript_lines=transcript,
        )

    out_file = PROJECT_ROOT / "demo_transcript.md"
    out_file.write_text("\n".join(transcript), encoding="utf-8")
    print(f"\nLive demonstration completed successfully. Transcript saved to: {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
