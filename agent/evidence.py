"""Evidence collection and indexing for grounded verification."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field


class GroundTruthFact(BaseModel):
    """An established factual data point extracted from an MCP tool observation."""

    fact_type: str  # e.g., 'top_product', 'revenue', 'growth_pct', 'absolute_change'
    subject: str    # e.g., product name or period name
    numeric_value: Optional[float] = None
    string_value: Optional[str] = None
    source_tool: str
    details: Dict[str, Any] = Field(default_factory=dict)


class EvidenceRecord:
    """Maintains and organizes factual observations collected during tool execution."""

    def __init__(self):
        self.raw_observations: List[Dict[str, Any]] = []
        self.facts: List[GroundTruthFact] = []
        self.known_products: Set[str] = set()
        self.revenue_by_product_and_period: Dict[str, float] = {}
        self.top_products_by_period: Dict[str, str] = {}
        self.period_comparisons: List[Dict[str, Any]] = []
        self.documentation_observations: List[Dict[str, Any]] = []
        self.filesystem_observations: List[Dict[str, Any]] = []
        self.external_observations: List[Dict[str, Any]] = []

    def add_observation(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        tool_result: Dict[str, Any],
        server_name: Optional[str] = None,
    ) -> None:
        """Parse and index facts from a tool execution result."""
        base_tool_name = tool_name.split("__", 1)[-1]
        self.raw_observations.append({
            "tool_name": tool_name,
            "base_tool_name": base_tool_name,
            "server_name": server_name,
            "tool_args": tool_args,
            "tool_result": tool_result,
        })

        if tool_result.get("status") == "error":
            return

        if base_tool_name == "calculate_metrics":
            prod_filter = tool_args.get("product")
            records_count = tool_result.get("total_records", 0)
            start = tool_args.get("start_date", "all")
            end = tool_args.get("end_date", "all")
            period_key = f"{start}_to_{end}"

            # If a specific product filter was provided and returned zero records:
            # record that this product had 0 records / $0 revenue in this period.
            # Do NOT record period-wide total_revenue = 0.0.
            if prod_filter and records_count == 0:
                self.facts.append(
                    GroundTruthFact(
                        fact_type="product_zero_records",
                        subject=str(prod_filter),
                        numeric_value=0.0,
                        string_value=str(prod_filter),
                        source_tool="calculate_metrics",
                        details={"period": period_key, "records": 0, "revenue": 0.0},
                    )
                )
                return

            top_prod = tool_result.get("top_product")
            top_rev = tool_result.get("top_product_revenue")
            tot_rev = tool_result.get("total_revenue")

            if top_prod:
                self.known_products.add(top_prod)
                self.top_products_by_period[period_key] = top_prod
                self.facts.append(
                    GroundTruthFact(
                        fact_type="top_product",
                        subject=period_key,
                        string_value=top_prod,
                        numeric_value=float(top_rev) if top_rev is not None else None,
                        source_tool="calculate_metrics",
                        details={"start_date": start, "end_date": end, "revenue": top_rev},
                    )
                )

            low_prod = tool_result.get("lowest_product")
            low_rev = tool_result.get("lowest_product_revenue")
            if not low_prod and tool_result.get("product_rankings"):
                rankings = tool_result.get("product_rankings", [])
                if rankings:
                    low_prod = rankings[-1].get("product")
                    low_rev = rankings[-1].get("total_revenue")

            if low_prod:
                self.known_products.add(low_prod)
                self.facts.append(
                    GroundTruthFact(
                        fact_type="lowest_product",
                        subject=period_key,
                        string_value=low_prod,
                        numeric_value=float(low_rev) if low_rev is not None else None,
                        source_tool="calculate_metrics",
                        details={"start_date": start, "end_date": end, "revenue": low_rev},
                    )
                )

            # Only record period-wide total_revenue if NO product filter was applied
            if not prod_filter and tot_rev is not None and records_count > 0:
                self.facts.append(
                    GroundTruthFact(
                        fact_type="total_revenue",
                        subject=period_key,
                        numeric_value=float(tot_rev),
                        source_tool="calculate_metrics",
                        details={"start_date": start, "end_date": end, "record_count": records_count},
                    )
                )
                self.facts.append(
                    GroundTruthFact(
                        fact_type="order_count",
                        subject=period_key,
                        numeric_value=float(records_count),
                        source_tool="calculate_metrics",
                        details={"start_date": start, "end_date": end},
                    )
                )
            elif prod_filter and tot_rev is not None and records_count > 0:
                self.facts.append(
                    GroundTruthFact(
                        fact_type="product_revenue",
                        subject=str(prod_filter),
                        numeric_value=float(tot_rev),
                        source_tool="calculate_metrics",
                        details={"period": period_key},
                    )
                )

            for item in tool_result.get("product_rankings", []):
                p_name = item.get("product")
                p_rev = item.get("total_revenue")
                if p_name and p_rev is not None:
                    self.known_products.add(p_name)
                    rev_key = f"{p_name}::{period_key}"
                    self.revenue_by_product_and_period[rev_key] = float(p_rev)
                    self.facts.append(
                        GroundTruthFact(
                            fact_type="product_revenue",
                            subject=p_name,
                            numeric_value=float(p_rev),
                            source_tool="calculate_metrics",
                            details={"period": period_key, "units_sold": item.get("units_sold")},
                        )
                    )

        elif base_tool_name == "compare_periods":
            comp = tool_result.get("comparison", {})
            p_a = tool_result.get("period_a", {})
            p_b = tool_result.get("period_b", {})
            prod = tool_result.get("product_filter") or tool_args.get("product") or "all"

            rev_a = p_a.get("total_revenue")
            rev_b = p_b.get("total_revenue")
            abs_change = comp.get("absolute_change")
            pct_growth = comp.get("percentage_growth")

            if prod and prod != "all":
                self.known_products.add(prod)

            self.period_comparisons.append({
                "product": prod,
                "period_a": p_a,
                "period_b": p_b,
                "comparison": comp,
            })

            if pct_growth is not None:
                self.facts.append(
                    GroundTruthFact(
                        fact_type="percentage_growth",
                        subject=prod,
                        numeric_value=float(pct_growth),
                        source_tool="compare_periods",
                        details={
                            "period_a_revenue": rev_a,
                            "period_b_revenue": rev_b,
                            "absolute_change": abs_change,
                        },
                    )
                )

            if abs_change is not None:
                self.facts.append(
                    GroundTruthFact(
                        fact_type="absolute_change",
                        subject=prod,
                        numeric_value=float(abs_change),
                        source_tool="compare_periods",
                        details={"period_a_revenue": rev_a, "period_b_revenue": rev_b},
                    )
                )

            if rev_a is not None:
                self.facts.append(
                    GroundTruthFact(
                        fact_type="period_a_revenue",
                        subject=prod,
                        numeric_value=float(rev_a),
                        source_tool="compare_periods",
                    )
                )
            if rev_b is not None:
                self.facts.append(
                    GroundTruthFact(
                        fact_type="period_b_revenue",
                        subject=prod,
                        numeric_value=float(rev_b),
                        source_tool="compare_periods",
                    )
                )

        elif base_tool_name == "get_sales_data":
            records = tool_result.get("records", [])
            for r in records:
                p = r.get("product")
                if p:
                    self.known_products.add(p)
            prod_filter = tool_args.get("product")
            if prod_filter and not records:
                start = tool_args.get("start_date", "all")
                end = tool_args.get("end_date", "all")
                period_key = f"{start}_to_{end}"
                self.facts.append(
                    GroundTruthFact(
                        fact_type="product_zero_records",
                        subject=str(prod_filter),
                        numeric_value=0.0,
                        string_value=str(prod_filter),
                        source_tool="get_sales_data",
                        details={"period": period_key, "records": 0, "revenue": 0.0},
                    )
                )
                return

            if records:
                tot_rev = sum(float(r.get("revenue", 0.0)) for r in records)
                start = tool_args.get("start_date", "all")
                end = tool_args.get("end_date", "all")
                period_key = f"{start}_to_{end}"
                if not prod_filter:
                    self.facts.append(
                        GroundTruthFact(
                            fact_type="total_revenue",
                            subject=period_key,
                            numeric_value=round(tot_rev, 2),
                            source_tool="get_sales_data",
                            details={"record_count": len(records)},
                        )
                    )
                    self.facts.append(
                        GroundTruthFact(
                            fact_type="order_count",
                            subject=period_key,
                            numeric_value=float(len(records)),
                            source_tool="get_sales_data",
                            details={"start_date": start, "end_date": end},
                        )
                    )
                prod_totals: Dict[str, float] = {}
                for r in records:
                    p = r.get("product")
                    if p:
                        prod_totals[p] = prod_totals.get(p, 0.0) + float(r.get("revenue", 0.0))
                if prod_totals:
                    top_p = max(prod_totals, key=prod_totals.get)
                    lowest_p = min(prod_totals, key=prod_totals.get)
                    self.top_products_by_period[period_key] = top_p
                    self.facts.append(
                        GroundTruthFact(
                            fact_type="top_product",
                            subject=period_key,
                            string_value=top_p,
                            numeric_value=round(prod_totals[top_p], 2),
                            source_tool="get_sales_data",
                            details={"revenue": round(prod_totals[top_p], 2)},
                        )
                    )
                    self.facts.append(
                        GroundTruthFact(
                            fact_type="lowest_product",
                            subject=period_key,
                            string_value=lowest_p,
                            numeric_value=round(prod_totals[lowest_p], 2),
                            source_tool="get_sales_data",
                            details={"revenue": round(prod_totals[lowest_p], 2)},
                        )
                    )
                    for prod_name, p_rev in prod_totals.items():
                        self.facts.append(
                            GroundTruthFact(
                                fact_type="product_revenue",
                                subject=prod_name,
                                numeric_value=round(p_rev, 2),
                                source_tool="get_sales_data",
                                details={"period": period_key},
                            )
                        )

        elif base_tool_name in {"write_file", "list_files", "read_file"} or server_name == "filesystem_mcp":
            self.filesystem_observations.append({
                "tool_name": tool_name,
                "tool_args": tool_args,
                "tool_result": tool_result,
            })
            if base_tool_name == "write_file":
                rel_path = str(tool_result.get("relative_path") or tool_args.get("filename") or "report")
                bytes_written = float(tool_result.get("bytes_written", 0))
                self.facts.append(
                    GroundTruthFact(
                        fact_type="file_written",
                        subject=rel_path,
                        numeric_value=bytes_written,
                        string_value=str(tool_result.get("path", rel_path)),
                        source_tool=tool_name,
                        details={"action": tool_result.get("action", "created")},
                    )
                )
            elif base_tool_name == "list_files":
                files = tool_result.get("files", [])
                file_names = [str(f.get("relative_path") or f.get("name", "")) for f in files if isinstance(f, dict)]
                self.facts.append(
                    GroundTruthFact(
                        fact_type="files_listed",
                        subject=str(tool_result.get("directory", "generated_reports")),
                        numeric_value=float(tool_result.get("total_files", len(files))),
                        string_value=", ".join(file_names),
                        source_tool=tool_name,
                    )
                )
            elif base_tool_name == "read_file":
                rel_path = str(tool_result.get("relative_path") or tool_args.get("filename") or "report")
                size_bytes = float(tool_result.get("size_bytes", 0))
                self.facts.append(
                    GroundTruthFact(
                        fact_type="file_read",
                        subject=rel_path,
                        numeric_value=size_bytes,
                        string_value=str(tool_result.get("content", ""))[:1000],
                        source_tool=tool_name,
                    )
                )

        elif (
            server_name == "openai_docs_mcp"
            or "docs" in (server_name or "").lower()
            or base_tool_name in {
                "search_openai_docs",
                "list_openai_docs",
                "fetch_openai_doc",
                "list_api_endpoints",
                "get_openapi_spec",
            }
        ):
            raw_text = str(tool_result.get("raw_output") or json.dumps(tool_result))
            urls: List[str] = []
            for hit in tool_result.get("hits", []) or []:
                if isinstance(hit, dict) and hit.get("url"):
                    urls.append(str(hit["url"]))
            if tool_args.get("url"):
                urls.append(str(tool_args["url"]))
            subject = str(tool_args.get("query") or tool_args.get("url") or base_tool_name)
            self.documentation_observations.append({
                "tool_name": tool_name,
                "tool_args": tool_args,
                "urls": urls,
                "raw_text": raw_text,
            })
            self.facts.append(
                GroundTruthFact(
                    fact_type="documentation_retrieved",
                    subject=subject,
                    string_value=raw_text[:800],
                    source_tool=tool_name,
                    details={"server_name": server_name, "urls": urls, "raw_text": raw_text},
                )
            )

        else:
            raw_text = str(tool_result.get("raw_output") or json.dumps(tool_result))
            self.external_observations.append({
                "tool_name": tool_name,
                "server_name": server_name,
                "tool_args": tool_args,
                "tool_result": tool_result,
            })
            self.facts.append(
                GroundTruthFact(
                    fact_type="external_tool_result",
                    subject=tool_name,
                    string_value=raw_text[:500],
                    source_tool=tool_name,
                    details={"server_name": server_name, "raw_text": raw_text},
                )
            )

    def get_summary_text(self) -> str:
        """Return formatted bullet points of established ground truth facts."""
        if not self.facts and not self.raw_observations:
            return "No verified facts established yet."

        lines = []
        for f in self.facts:
            if f.fact_type == "top_product":
                lines.append(f"- Top product for {f.subject}: '{f.string_value}' (${f.numeric_value:,.2f})")
            elif f.fact_type == "lowest_product":
                lines.append(f"- Lowest revenue product for {f.subject}: '{f.string_value}' (${f.numeric_value:,.2f})")
            elif f.fact_type == "product_revenue":
                lines.append(f"- Revenue for '{f.subject}' in {f.details.get('period', 'period')}: ${f.numeric_value:,.2f}")
            elif f.fact_type == "percentage_growth":
                lines.append(f"- Growth for '{f.subject}': {f.numeric_value:+.2f}% (Absolute: ${f.details.get('absolute_change', 0):+,.2f})")
            elif f.fact_type == "total_revenue":
                lines.append(f"- Total revenue for {f.subject}: ${f.numeric_value:,.2f}")
            elif f.fact_type == "product_zero_records":
                lines.append(f"- No sales records found for product '{f.subject}' in {f.details.get('period', 'period')} ($0.00 revenue across 0 orders)")
            elif f.fact_type == "file_written":
                lines.append(f"- Saved report '{f.string_value}' ({int(f.numeric_value or 0)} bytes, action={f.details.get('action', 'created')}) via {f.source_tool}")
            elif f.fact_type == "files_listed":
                lines.append(f"- Listed {int(f.numeric_value or 0)} file(s) in {f.subject}: [{f.string_value}] via {f.source_tool}")
            elif f.fact_type == "file_read":
                lines.append(f"- Read file '{f.subject}' ({int(f.numeric_value or 0)} bytes) via {f.source_tool}")
            elif f.fact_type == "documentation_retrieved":
                urls = f.details.get("urls", [])
                url_note = f" (URLs: {', '.join(urls[:3])})" if urls else ""
                lines.append(f"- Retrieved technical documentation for '{f.subject}' via {f.source_tool}{url_note}")
            elif f.fact_type == "external_tool_result":
                lines.append(f"- Executed external MCP tool '{f.subject}': {f.string_value}")

        # Include structured complete ranking if present in observations
        for obs in self.raw_observations:
            base_name = obs.get("base_tool_name") or str(obs.get("tool_name", "")).split("__", 1)[-1]
            if base_name == "calculate_metrics":
                res = obs.get("tool_result", {})
                rankings = res.get("product_rankings")
                if rankings:
                    ranking_bullets = [
                        f"  {idx+1}. {item.get('product')}: ${item.get('total_revenue', 0.0):,.2f}"
                        for idx, item in enumerate(rankings)
                    ]
                    lines.append("- Complete Product Rankings (Highest to Lowest):\n" + "\n".join(ranking_bullets))
                    break

        return "\n".join(lines)
