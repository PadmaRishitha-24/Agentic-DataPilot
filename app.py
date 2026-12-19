"""Agentic DataPilot: Streamlit Web Application.

A multi-MCP agentic dashboard showcasing dynamic tool discovery across stdio
and Streamable HTTP MCP servers, local Ollama reasoning, deterministic grounding
verification, and transparent multi-MCP execution traces.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
import streamlit as st

from config import (
    DEFAULT_MODEL,
    FILESYSTEM_MCP_URL,
    MAX_AGENT_ITERATIONS,
    OLLAMA_BASE_URL,
    OPENAI_DOCS_MCP_URL,
    SALES_DATA_PATH,
)
import agent.core as agent_core_mod
import agent.evidence as agent_evidence_mod
import agent.llm as agent_llm_mod
import agent.schemas as agent_schemas_mod
import agent.verifier as agent_verifier_mod
import tools.sales_tools as sales_tools_pkg
from agent.llm import OllamaLLM, OllamaUnavailableError
from agent.schemas import AgentResponse
from mcp_server.manager import MultiMCPManager


# Page configuration
st.set_page_config(
    page_title="Agentic DataPilot",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (preserved from existing app)
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .badge-bar {
        display: flex;
        gap: 0.75rem;
        margin-bottom: 1.5rem;
        flex-wrap: wrap;
    }
    .badge {
        padding: 0.3rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }
    .badge-green {
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .badge-blue {
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }
    .badge-purple {
        background-color: #FAF5FF;
        color: #7E22CE;
        border: 1px solid #E9D5FF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def run_coroutine_in_worker(coro):
    """Run an async coroutine synchronously on a dedicated thread."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, coro)
        return future.result()


async def discover_multi_mcp_async() -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Connect to all configured MCP servers and discover tools dynamically."""
    async with MultiMCPManager() as manager:
        return (
            manager.get_server_statuses(),
            manager.get_tools_by_server(),
            manager.get_tool_definitions(),
        )


async def execute_agent_query_async(
    query: str,
    max_iterations: int = MAX_AGENT_ITERATIONS,
    confirmed_actions: Optional[Set[str]] = None,
) -> Tuple[AgentResponse, List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Execute the DataPilot agent over MultiMCPManager and local Ollama."""
    importlib.reload(sales_tools_pkg)
    importlib.reload(agent_schemas_mod)
    importlib.reload(agent_evidence_mod)
    importlib.reload(agent_verifier_mod)
    importlib.reload(agent_llm_mod)
    importlib.reload(agent_core_mod)

    async with MultiMCPManager() as manager:
        statuses = manager.get_server_statuses()
        tools_by_server = manager.get_tools_by_server()
        mcp_tools = manager.get_tool_definitions()
        llm = agent_llm_mod.OllamaLLM()
        pilot_agent = agent_core_mod.DataPilotAgent(
            mcp_client=manager,
            llm=llm,
            max_iterations=max_iterations,
            confirmed_actions=confirmed_actions,
        )
        response = await pilot_agent.run(query, confirmed_actions=confirmed_actions)
        return response, mcp_tools, tools_by_server, statuses


def _status_badge(status: str) -> str:
    """Format a clean human-readable status label."""
    mapping = {
        "connected": "Connected",
        "disconnected": "Disconnected",
        "error": "Unavailable / Error",
        "not_configured": "Optional (Not configured)",
        "disabled": "Disabled",
    }
    return mapping.get(status, status.title())


# Initialize session state
st.session_state.setdefault("user_input_query", "Find October's total revenue and highest-revenue product.")
st.session_state.setdefault("confirmed_actions", set())

# Check Ollama and Dataset Availability
ollama_llm = OllamaLLM()
ollama_ok = ollama_llm.check_health()
dataset_exists = Path(SALES_DATA_PATH).exists()

if "mcp_statuses" not in st.session_state:
    try:
        statuses, tools_by_server, discovered = run_coroutine_in_worker(discover_multi_mcp_async())
        st.session_state["mcp_statuses"] = statuses
        st.session_state["mcp_tools_by_server"] = tools_by_server
        st.session_state["discovered_tools"] = discovered
        st.session_state["mcp_discovery_error"] = None
    except Exception as e:
        st.session_state["mcp_statuses"] = []
        st.session_state["mcp_tools_by_server"] = {}
        st.session_state["discovered_tools"] = []
        st.session_state["mcp_discovery_error"] = str(e)


# SIDEBAR
with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/airplane-take-off.png",
        width=64,
        alt="Agentic DataPilot icon",
    )
    st.title("Agentic DataPilot")
    st.caption("Multi-MCP Agentic Analytics & Research")

    st.divider()
    st.subheader("System status")
    if ollama_ok:
        st.success(f"Ollama online (`{DEFAULT_MODEL}`)", icon=":material/check_circle:")
    else:
        st.error(f"Ollama offline (`{OLLAMA_BASE_URL}`)", icon=":material/error:")
        st.caption("Run `ollama serve` in a terminal to start local inference.")

    if dataset_exists:
        st.success(f"Dataset loaded (`{Path(SALES_DATA_PATH).name}`)", icon=":material/table_chart:")
    else:
        st.error(f"Dataset missing: {SALES_DATA_PATH}", icon=":material/error:")

    st.divider()
    st.subheader("MCP server connections")
    if st.button("Refresh MCP connections", icon=":material/refresh:", width="stretch"):
        try:
            statuses, tools_by_server, discovered = run_coroutine_in_worker(discover_multi_mcp_async())
            st.session_state["mcp_statuses"] = statuses
            st.session_state["mcp_tools_by_server"] = tools_by_server
            st.session_state["discovered_tools"] = discovered
            st.session_state["mcp_discovery_error"] = None
        except Exception as e:
            st.session_state["mcp_discovery_error"] = str(e)

    if st.session_state.get("mcp_discovery_error"):
        st.warning(f"Discovery warning: {st.session_state['mcp_discovery_error']}")

    for srv in st.session_state.get("mcp_statuses", []):
        s_status = srv.get("status", "unknown")
        if s_status == "connected":
            st.success(
                f"{srv.get('display_name', srv['name'])} ({srv['transport']}) — {srv.get('tool_count', 0)} tools",
                icon=":material/link:",
            )
        elif s_status == "not_configured":
            st.info(
                f"{srv.get('display_name', srv['name'])} ({srv['transport']}) — optional, not configured",
                icon=":material/info:",
            )
        else:
            st.warning(
                f"{srv.get('display_name', srv['name'])} ({srv['transport']}) — unavailable",
                icon=":material/link_off:",
            )

    st.divider()
    st.subheader("Available MCP tools")
    st.caption("Dynamically discovered via `list_tools()` and grouped by server:")

    tools_by_server = st.session_state.get("mcp_tools_by_server", {})
    for srv in st.session_state.get("mcp_statuses", []):
        srv_name = srv["name"]
        srv_tools = tools_by_server.get(srv_name, [])
        if not srv_tools:
            continue
        with st.expander(f"{srv.get('display_name', srv_name)} ({len(srv_tools)})", expanded=(srv_name == "sales_mcp")):
            for tool in srv_tools:
                st.markdown(f"**`{tool['name']}`**")
                if tool.get("description"):
                    st.caption(tool["description"][:180] + ("..." if len(tool["description"]) > 180 else ""))
                params = tool.get("parameters", {}).get("properties", {})
                if params:
                    required = set(tool.get("parameters", {}).get("required", []))
                    param_summary = ", ".join(
                        f"{p}{'*' if p in required else ''}: {info.get('type', 'any')}"
                        for p, info in params.items()
                    )
                    st.code(param_summary, language="text")

    st.divider()
    st.subheader("Dataset summary")
    if dataset_exists:
        try:
            df = pd.read_csv(SALES_DATA_PATH)
            st.text(f"Total rows: {len(df)}")
            st.text(f"Date range: {df['date'].min()} to {df['date'].max()}")
            st.text(f"Unique products: {df['product'].nunique()}")
            if st.checkbox("View raw CSV sample"):
                st.dataframe(df.head(6), alt="Sample of local sales dataset CSV rows")
        except Exception as e:
            st.text(f"Error previewing dataset: {e}")

    st.divider()
    max_iter = st.slider("Max agent iterations", min_value=2, max_value=12, value=MAX_AGENT_ITERATIONS)


# MAIN CONTENT AREA
st.markdown('<div class="main-header">Agentic DataPilot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Multi-MCP Agentic AI System Combining Local Sales Analytics, HTTP Documentation Research, and Sandboxed Report Storage</div>',
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="badge-bar">
        <span class="badge badge-purple">Local LLM: Ollama ({DEFAULT_MODEL})</span>
        <span class="badge badge-blue">Multi-MCP: stdio + Streamable HTTP</span>
        <span class="badge badge-green">Deterministic Grounding Verifier</span>
        <span class="badge badge-green">Sandboxed Reports: generated_reports/</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Multi-MCP Server Connections & Tool Registry Panel
with st.container(border=True):
    st.subheader("MCP server connections & discovered tools")
    statuses = st.session_state.get("mcp_statuses", [])
    if statuses:
        conn_rows = [
            {
                "Server name": s.get("display_name") or s["name"],
                "Server ID": s["name"],
                "Transport": s["transport"],
                "Connection status": _status_badge(s["status"]),
                "Discovered tools": int(s.get("tool_count", 0)),
                "Endpoint / command": s.get("endpoint", ""),
                "Notes": s.get("error_message") or "Active and ready",
            }
            for s in statuses
        ]
        st.dataframe(
            pd.DataFrame(conn_rows),
            hide_index=True,
            alt="Connected MCP servers, transports, statuses, and discovered tool counts",
        )
    else:
        st.info("No MCP server status entries available yet. Click 'Refresh MCP connections' in the sidebar.")

    startup_exp = st.expander("Server startup commands & endpoint configuration")
    with startup_exp:
        st.markdown(
            f"""
            - **Sales MCP (`stdio`)**: Auto-launched by `MultiMCPManager` via `python -m mcp_server.server`
            - **OpenAI Documentation MCP (`streamable-http`)**: `{OPENAI_DOCS_MCP_URL}` (no API key required)
            - **Filesystem Reports MCP (`streamable-http`)**: Start separately via:
              ```powershell
              python -m mcp_server.filesystem_server
              ```
              Endpoint: `{FILESYSTEM_MCP_URL}` (sandboxed strictly to `generated_reports/`)
            - **Optional GitHub MCP (`streamable-http`)**: Set `GITHUB_TOKEN` environment variable to enable.
            """
        )

# Example Queries
st.markdown("##### Select a multi-MCP workflow or benchmark query:")
row1_col1, row1_col2, row1_col3, row1_col4 = st.columns(4)

with row1_col1:
    if st.button("Example 1: October sales", icon=":material/analytics:", width="stretch"):
        st.session_state["user_input_query"] = (
            "Find October's total revenue and highest-revenue product."
        )

with row1_col2:
    if st.button("Example 2: Save sales report", icon=":material/save:", width="stretch"):
        st.session_state["user_input_query"] = (
            "Analyse October sales and save the report as October_Report.md."
        )

with row1_col3:
    if st.button("Example 3: Docs research", icon=":material/menu_book:", width="stretch"):
        st.session_state["user_input_query"] = (
            "Explain Pandas aggregation using official technical documentation."
        )

with row1_col4:
    if st.button("Example 4: Full multi-MCP", icon=":material/hub:", width="stretch"):
        st.session_state["user_input_query"] = (
            "Analyse October sales, explain Pandas aggregation using documentation, and save the complete report."
        )

row2_col1, row2_col2, row2_col3 = st.columns(3)
with row2_col1:
    if st.button("Benchmark: Top product & growth", width="stretch"):
        st.session_state["user_input_query"] = (
            "Which product generated the highest revenue in October, and what was its percentage revenue growth compared with September?"
        )

with row2_col2:
    if st.button("Benchmark: Zero-baseline edge case", width="stretch"):
        st.session_state["user_input_query"] = (
            "What was the revenue and percentage growth for SolarKey Mechanical Keyboard between September and October 2024?"
        )

with row2_col3:
    if st.button("Benchmark: Product performance", width="stretch"):
        st.session_state["user_input_query"] = (
            "What was the total revenue and order count for CyberPhone Pro in October 2024?"
        )

user_query = st.text_area(
    "User query",
    key="user_input_query",
    height=90,
    help="Ask about sales metrics, technical documentation, saved reports, or combined multi-MCP workflows.",
)

allow_overwrite = st.checkbox(
    "Allow overwriting existing report files in generated_reports/ (destructive action confirmation)",
    value=False,
)

run_button = st.button(
    "Analyze with Agentic DataPilot",
    type="primary",
    icon=":material/play_arrow:",
    width="stretch",
)


def _execute_query(query_text: str, confirmations: Set[str]) -> None:
    with st.spinner("Agentic DataPilot is dynamically routing across MCP servers and verifying evidence..."):
        try:
            response, tools, tools_by_srv, srv_statuses = run_coroutine_in_worker(
                execute_agent_query_async(
                    query_text,
                    max_iterations=max_iter,
                    confirmed_actions=confirmations,
                )
            )
            st.session_state["last_response"] = response
            st.session_state["last_tools"] = tools
            st.session_state["mcp_tools_by_server"] = tools_by_srv
            st.session_state["mcp_statuses"] = srv_statuses
        except OllamaUnavailableError as e:
            st.error(f"Ollama Connection Error: {e}")
        except Exception as e:
            st.error(f"Unexpected execution error: {e}")


if run_button:
    if not user_query.strip():
        st.warning("Please enter a question to analyze.")
    elif not ollama_ok:
        st.error(
            f"Local Ollama instance is not running on {OLLAMA_BASE_URL}. "
            f"Please start Ollama with 'ollama serve' and ensure model '{DEFAULT_MODEL}' is available."
        )
    else:
        confs: Set[str] = {"overwrite"} if allow_overwrite else set()
        _execute_query(user_query, confs)


# DISPLAY RESULTS
if "last_response" in st.session_state:
    resp: AgentResponse = st.session_state["last_response"]

    st.divider()
    st.subheader("Grounded result & verification")

    # 1. Final Answer / Confirmation Card
    st.markdown("### Grounded final answer")
    if resp.status == "completed":
        st.success(f"**Verified answer:** {resp.final_answer}")
    elif resp.status == "confirmation_required" and resp.pending_confirmation:
        pending = resp.pending_confirmation
        fname = pending.get("filename") or "existing report"
        st.warning(
            pending.get("message") or f"Overwriting '{fname}' requires explicit user confirmation.",
            title="Confirmation required for destructive action",
            icon=":material/warning:",
        )
        if st.button(
            f"Confirm overwrite of '{fname}' and re-run",
            type="primary",
            icon=":material/check:",
            key="confirm_overwrite_btn",
        ):
            _execute_query(resp.query, {"overwrite", f"overwrite:{fname}"})
            st.rerun()
    elif resp.status == "unverified":
        st.warning(f"**Unverified candidate answer:** {resp.final_answer}")
        st.caption(
            "Grounding Protection Alert: The system refused to present this candidate answer as authoritative "
            "because it could not be 100% verified against tool evidence."
        )
    elif resp.status == "clarification_needed":
        st.info(f"**Clarification requested:** {resp.clarification_needed}")
    else:
        st.error(
            f"**Execution halted:** {resp.error_message or 'Max iterations reached without verified conclusion.'}"
        )

    # 2. Deterministic Verification Card
    if resp.verification:
        ver = resp.verification
        is_verified = ver.get("is_verified", False)
        confidence = ver.get("confidence_score", 0.0)

        v_col1, v_col2 = st.columns([1, 3])
        with v_col1:
            if is_verified:
                st.metric("Grounding status", "VERIFIED", delta="100% Match", border=True)
            else:
                st.metric("Grounding status", "UNVERIFIED", delta="-Discrepancy", delta_color="inverse", border=True)
            st.metric("Confidence score", f"{confidence * 100:.1f}%", border=True)

        with v_col2:
            st.markdown(f"**Verifier explanation:** {ver.get('explanation', '')}")

            claims = ver.get("verified_claims", [])
            if claims:
                st.markdown("**Grounded facts checked:**")
                for c in claims:
                    st.markdown(f"- `{c}`")

            contradictions = ver.get("contradictions", [])
            if contradictions:
                st.markdown("**Contradictions detected:**")
                for cd in contradictions:
                    st.markdown(f"- `{cd}`")

            unsupported = ver.get("unsupported_claims", [])
            if unsupported:
                st.markdown("**Unsupported numbers/claims:**")
                for u in unsupported:
                    st.markdown(f"- `{u}`")

            missing = ver.get("missing_evidence", [])
            if missing:
                st.markdown("**Missing required evidence:**")
                for m in missing:
                    st.markdown(f"- `{m}`")

    # 3. Multi-MCP Execution Trace
    st.divider()
    st.subheader(f"Multi-MCP execution trace ({len(resp.steps)} steps)")
    st.caption("Step-by-step breakdown of server routing, tool calls, input arguments, results, and status:")

    trace_rows = []
    for step in resp.steps:
        dec = step.decision
        trace_rows.append(
            {
                "Step": step.step_number,
                "Server used": step.server_name or ("agent" if dec.action != "call_tool" else "unknown"),
                "Transport": step.transport or "-",
                "Tool called": dec.tool_name if dec.action == "call_tool" else dec.action.upper(),
                "Input arguments": json.dumps(dec.tool_args or {}) if dec.action == "call_tool" else "-",
                "Execution result": (step.observation_summary or "")[:200],
                "Status": "Failed" if step.is_error else "Success",
            }
        )

    if trace_rows:
        st.dataframe(
            pd.DataFrame(trace_rows),
            hide_index=True,
            alt="Multi-MCP execution trace showing step, server, tool, arguments, result, and status",
        )

    for step in resp.steps:
        dec = step.decision
        srv_label = f" [{step.server_name} | {step.transport}]" if step.server_name else ""
        status_label = "FAILED" if step.is_error else "SUCCESS"
        with st.expander(
            f"Step {step.step_number}: {dec.action.upper()}"
            + (f" -> {dec.tool_name}{srv_label}" if dec.action == "call_tool" else "")
            + f" ({status_label})",
            expanded=True,
        ):
            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.markdown(f"**Action:** `{dec.action}`")
                st.markdown(f"**Rationale:** *\"{dec.rationale}\"*")
                if dec.action == "call_tool":
                    st.markdown(f"**Server used:** `{step.server_name or 'unknown'}` (`{step.transport or 'unknown'}`)")
                    st.markdown(f"**MCP tool:** `{dec.tool_name}`")
                    st.markdown("**Input arguments:**")
                    st.json(dec.tool_args or {})
            with col_b:
                if step.observation_summary:
                    st.markdown("**Execution result:**")
                    if step.is_error:
                        st.error(step.observation_summary)
                    else:
                        st.info(step.observation_summary)
                if step.tool_result:
                    with st.expander("Raw JSON tool result"):
                        st.json(step.tool_result)

    # 4. Evidence Store Inspector
    st.divider()
    with st.expander("Inspect evidence store (structured multi-MCP facts)"):
        if resp.evidence_summary:
            st.text(resp.evidence_summary)
        else:
            st.caption("No evidence records gathered.")
