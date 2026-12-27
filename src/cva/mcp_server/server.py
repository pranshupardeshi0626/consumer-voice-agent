"""Official MCP Python SDK (mcp v2.x MCPServer) exposing 4 tools.

SECURITY INVARIANT:
- Only search_reviews, get_trend, compare_products, and create_ticket are exposed.
- There is NO tool to create, modify, or forge human approvals.
- create_ticket enforces human approval both in Python code and via PostgreSQL constraints.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from mcp.server import MCPServer

from cva.config import get_settings
from cva.db import get_conn
from cva.mcp_server.tools import (
    compare_products_tool,
    create_ticket_gated,
    get_trend_tool,
    search_reviews_tool,
)
from cva.providers.metering import metered_embedding


def create_mcp_server() -> MCPServer:
    """Build and configure the Consumer Voice Agent MCP server."""
    mcp = MCPServer("consumer-voice-agent")

    @mcp.tool()
    def search_reviews(
        query: str,
        parent_asin: str | None = None,
        complaint_type: str | None = None,
        as_of_month: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Semantic search over ingested grocery reviews (pgvector). Returns cited REV:<id> rows."""
        settings = get_settings().as_role("mcp")
        emb = metered_embedding(settings, "mcp_search")
        parsed_month = date.fromisoformat(as_of_month) if as_of_month else None
        with get_conn(settings) as conn:
            return search_reviews_tool(
                conn,
                query=query,
                embedding_provider=emb,
                parent_asin=parent_asin,
                complaint_type=complaint_type,
                as_of_month=parsed_month,
                top_k=top_k,
            )

    @mcp.tool()
    def get_trend(
        parent_asin: str,
        complaint_type: str | None = None,
        months: int = 12,
    ) -> dict[str, Any]:
        """Get deterministic monthly review volume, average rating, and complaint metrics (historical data ends 2023)."""
        settings = get_settings().as_role("mcp")
        with get_conn(settings) as conn:
            return get_trend_tool(
                conn,
                parent_asin=parent_asin,
                complaint_type=complaint_type,
                months=months,
            )

    @mcp.tool()
    def compare_products(
        parent_asins: list[str],
        complaint_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Compare review stats, tagged complaint counts, and verified openFDA matches across products."""
        settings = get_settings().as_role("mcp")
        with get_conn(settings) as conn:
            return compare_products_tool(
                conn,
                parent_asins=parent_asins,
                complaint_type=complaint_type,
            )

    @mcp.tool()
    def create_ticket(
        approval_id: int,
    ) -> dict[str, Any]:
        """Create the ticket a human approved. Its text is the approved recommendation, unchanged."""
        settings = get_settings().as_role("mcp")
        with get_conn(settings) as conn:
            return create_ticket_gated(
                conn,
                approval_id=approval_id,
            )

    return mcp


def main() -> None:
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
