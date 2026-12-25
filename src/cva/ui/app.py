"""Consumer Voice Control Tower — Streamlit + Plotly UI (calls FastAPI ONLY; zero DB access)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cva.ui.api_client import APIError, ControlTowerClient

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
ACCENT_TEAL = "#0F766E"
MUTED_SLATE = "#64748B"

STATUS_BADGES = {
    "open": "🔵 Open",
    "approved": "✅ Approved",
    "rejected": "⛔ Rejected",
    "needs_evidence": "❓ Needs Evidence",
    "ticket_created": "🎫 Ticket Created",
    "supported": "✅ Supported",
    "insufficient_evidence": "❓ Insufficient Evidence",
    "critical": "🛑 Critical",
    "high": "▲ High",
    "warning": "● Warning",
    "medium": "◆ Medium",
    "low": "○ Low",
}


def badge(value: str | None) -> str:
    if not value:
        return "—"
    return STATUS_BADGES.get(value.lower(), value)


def _load_css() -> None:
    css_path = Path(__file__).with_name("styles.css")
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _render_banner(text: str = "Historical replay: data ends in September 2023 (not live monitoring).") -> None:
    st.markdown(f'<div class="cva-banner">🕒 <strong>{text}</strong></div>', unsafe_allow_html=True)


def _login_view() -> None:
    st.title("Consumer Voice Control Tower")
    _render_banner()
    st.write("Sign in with a `viewer` (read-only) or `approver` account configured in `.env`.")
    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        client = ControlTowerClient(API_BASE_URL)
        try:
            res = client.login(email, password)
        except APIError as exc:
            st.error(f"Sign-in failed ({exc.status_code}): {exc.detail}")
            return
        except Exception as exc:  # noqa: BLE001 - show friendly connection error in UI
            st.error(f"Could not reach FastAPI backend at {API_BASE_URL}: {exc}")
            return
        st.session_state["token"] = res["access_token"]
        st.session_state["user"] = res["user"]
        st.rerun()


def _page_overview(client: ControlTowerClient) -> None:
    st.header("Overview")
    data = client.get_overview()
    k = data["kpis"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open Alerts", k["open_alerts"])
    c2.metric("Products Monitored", k["products_monitored"], help=f"{k['products_with_upc']} have valid UPCs")
    c3.metric("Tagged / Total Reviews", f"{k['tagged_reviews']:,} / {k['total_reviews']:,}")
    qv = f"{k['quote_verified_pct']:.1f}%" if k["quote_verified_pct"] is not None else "n/a"
    c4.metric("Verified Quotes", qv, help=f"Out of {k['complaint_tags']} complaint tags")

    left, right = st.columns(2)
    with left:
        st.subheader("Monthly Review & Low-Rating Trend (1–2★)")
        trend = data["monthly_trend"]
        if not trend:
            st.info("No monthly review data available yet.")
        else:
            df = pd.DataFrame(trend)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=df["month"], y=df["total_reviews"], name="Total reviews", line={"color": MUTED_SLATE})
            )
            fig.add_trace(
                go.Scatter(x=df["month"], y=df["low_rating_1_2"], name="1–2★ reviews", line={"color": ACCENT_TEAL, "width": 3})
            )
            fig.update_layout(height=320, margin={"l": 20, "r": 20, "t": 20, "b": 20})
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Top Tagged Complaint Types")
        top_types = data["top_complaint_types"]
        if not top_types:
            st.info("No complaint tags yet. Run Phase 2 tagging to populate this chart.")
        else:
            df_t = pd.DataFrame(top_types)
            fig_t = px.bar(
                df_t,
                x="count",
                y="complaint_type",
                orientation="h",
                color_discrete_sequence=[ACCENT_TEAL],
            )
            fig_t.update_layout(height=320, margin={"l": 20, "r": 20, "t": 20, "b": 20}, yaxis_title="")
            st.plotly_chart(fig_t, use_container_width=True)

    st.subheader("Active Alerts Queue")
    alerts = client.list_alerts()["items"]
    if not alerts:
        st.info(
            "No alerts triggered under current thresholds (only 20 reviews are LLM-tagged so far; "
            "default rules require count ≥ 5, rise ≥ 50%, and share delta ≥ 5pp)."
        )
    else:
        st.dataframe(pd.DataFrame(alerts), use_container_width=True)


def _page_products(client: ControlTowerClient) -> None:
    st.header("Product Detail & Comparison")
    items = client.list_products()["items"]
    if not items:
        st.info("No products ingested yet.")
        return

    options = {f"{p['brand'] or '—'} — {p['title'][:60]} ({p['parent_asin']})": p["parent_asin"] for p in items}
    selected_label = st.selectbox("Select product", list(options.keys()))
    asin = options[selected_label]
    detail = client.get_product(asin)
    prod = detail["product"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Reviews", f"{prod['selected_reviews']:,}")
    c2.metric("Active Months", prod["active_months"])
    c3.metric("Avg Rating", f"{prod['average_rating']:.2f}" if prod["average_rating"] is not None else "n/a")
    c4.metric("UPC", prod["upc"] or "Missing")

    left, right = st.columns(2)
    with left:
        st.subheader("Monthly Reviews (last 36 active months)")
        trend = detail["monthly_trend"]
        if trend:
            df = pd.DataFrame(trend)
            fig = go.Figure()
            fig.add_bar(x=df["month"], y=df["total_reviews"], name="Total", marker_color=MUTED_SLATE)
            fig.add_bar(x=df["month"], y=df["low_rating_1_2"], name="1–2★", marker_color=ACCENT_TEAL)
            fig.update_layout(barmode="overlay", height=300, margin={"l": 20, "r": 20, "t": 20, "b": 20})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No monthly history found.")
    with right:
        st.subheader("Tagged Complaint Breakdown")
        bd = detail["complaint_breakdown"]
        if bd:
            fig_b = px.bar(pd.DataFrame(bd), x="complaint_type", y="count", color_discrete_sequence=[ACCENT_TEAL])
            fig_b.update_layout(height=300, margin={"l": 20, "r": 20, "t": 20, "b": 20})
            st.plotly_chart(fig_b, use_container_width=True)
        else:
            st.info("No LLM complaint tags yet for this product.")

    st.subheader("openFDA Recall Links (Strictly Matched vs Contextual Only)")
    recalls = detail["recalls"]
    if not recalls:
        st.info("No openFDA recall records linked to this product.")
    else:
        for rec in recalls:
            status_txt = "✅ VERIFIED MATCH (applies)" if rec["applies_to_product"] else "ℹ️ Contextual only (does NOT apply)"
            st.markdown(
                f"**{status_txt}** — <span class='cva-source-id'>{rec['source_id']}</span> "
                f"| {rec['classification'] or '—'} | {rec['recall_initiation_date'] or '—'}",
                unsafe_allow_html=True,
            )
            st.caption(f"{rec['match_reason']} — {(rec['product_description'] or '')[:180]}")

    st.subheader("Compare Against Another Product")
    other_label = st.selectbox("Comparison product", list(options.keys()), index=min(1, len(options) - 1))
    other_asin = options[other_label]
    if other_asin != asin:
        comp = client.compare_products([asin, other_asin])["items"]
        st.dataframe(pd.DataFrame(comp), use_container_width=True)


def _page_investigations(client: ControlTowerClient, user: dict) -> None:
    st.header("Alert Investigation & Human Approval")
    invs = client.list_investigations()["items"]
    if not invs:
        st.info("No investigations yet. Run scripts/run_investigation.py on a real product to create one.")
        return

    inv_options = {
        f"#{i['investigation_id']} | {i['parent_asin']} | {i['complaint_type']} | {badge(i['status'])}": i[
            "investigation_id"
        ]
        for i in invs
    }
    chosen_id = inv_options[st.selectbox("Select investigation", list(inv_options.keys()))]
    data = client.get_investigation(chosen_id)
    inv = data["investigation"]
    rec = inv["recommendation"] or {}
    chk = inv["checker"] or {}

    main_col, side_col = st.columns([2, 1])
    with main_col:
        st.subheader(rec.get("headline") or f"Investigation #{inv['investigation_id']}")
        st.write(
            f"**Product:** {inv['product_title']} (`{inv['parent_asin']}`)  |  "
            f"**Outcome:** {badge(rec.get('outcome'))}  |  **Urgency:** {badge(rec.get('urgency'))}"
        )
        st.info(f"**Recommended action:** {rec.get('recommended_action', '—')}  \n**Owner:** {rec.get('owner_team', '—')}")

        if rec.get("caveats"):
            for cav in rec["caveats"]:
                st.caption(f"• {cav}")

        st.subheader("Cited Evidence Quotes")
        ev = data["evidence_reviews"]
        if not ev:
            st.info("No cited reviews attached.")
        else:
            for r in ev:
                v_label = "✅ Verified verbatim" if r["quote_verified"] else "⚠️ Unverified"
                st.markdown(
                    f'<div class="cva-card"><span class="cva-source-id">{r["source_id"]}</span> '
                    f'<strong>{r["rating"]}★</strong> | {r["review_month"]} | '
                    f'{r["complaint_type"] or "untagged"} | {v_label}<br/>'
                    f'<em>"{r["exact_quote"] or r["text"][:220]}"</em></div>',
                    unsafe_allow_html=True,
                )

        st.subheader("Checker Objections & Guardrails")
        st.write(f"**Verdict:** {badge(chk.get('verdict'))}")
        issues = chk.get("issues") or []
        if issues:
            for iss in issues:
                st.warning(iss)
        else:
            st.success("Zero citation or recall-grounding issues flagged by code guards and Checker LLM.")

    with side_col:
        st.subheader("Human Decision")
        is_approver = user.get("role") == "approver"
        if not is_approver:
            st.warning("Read-only `viewer` role. Decisions require an `approver` account (enforced server-side by FastAPI).")

        with st.form(f"decision_form_{chosen_id}"):
            decision = st.radio(
                "Decision",
                ["approved", "rejected", "needs_evidence"],
                format_func=badge,
                disabled=not is_approver,
            )
            comment = st.text_area("Comment (optional)", disabled=not is_approver)
            create_tkt = st.checkbox(
                "Also create ticket if approved",
                value=True,
                disabled=not is_approver,
            )
            submit = st.form_submit_button("Submit decision", type="primary", disabled=not is_approver)
        if submit and is_approver:
            try:
                appr = client.submit_decision(chosen_id, decision, comment)
                st.success(f"Recorded {badge(appr['decision'])} (approval #{appr['approval_id']}).")
                if decision == "approved" and create_tkt:
                    tkt = client.create_ticket(
                        approval_id=appr["approval_id"],
                        title=rec.get("headline") or f"Action for {inv['parent_asin']}",
                        body=rec.get("recommended_action") or "Follow up on investigation findings.",
                        priority=rec.get("urgency") or "medium",
                        cited_sources=rec.get("cited_sources") or [],
                    )
                    st.success(f"Ticket #{tkt['ticket_id']} created (already_existed={tkt['already_existed']}).")
                st.rerun()
            except APIError as exc:
                st.error(f"API rejected action ({exc.status_code}): {exc.detail}")

        st.subheader("Agent Step Timeline")
        for step in inv.get("trace") or []:
            st.caption(
                f"Step {step.get('step')}: **{step.get('node')}** — "
                f"tokens in/out: {step.get('input_tokens', 0)}/{step.get('output_tokens', 0)}"
            )


def _page_tickets(client: ControlTowerClient) -> None:
    st.header("Tickets & Decision History")
    tab1, tab2 = st.tabs(["Tickets", "Decision History"])
    with tab1:
        tickets = client.list_tickets()["items"]
        if not tickets:
            st.info("No tickets created yet. Tickets can ONLY be created after a human `approver` approves an investigation.")
        else:
            st.dataframe(pd.DataFrame(tickets), use_container_width=True)
    with tab2:
        approvals = client.list_approvals()["items"]
        if not approvals:
            st.info("No human approval decisions recorded yet.")
        else:
            st.dataframe(pd.DataFrame(approvals), use_container_width=True)


def _page_briefs(client: ControlTowerClient) -> None:
    st.header("Weekly Brief (Historical Replay)")
    briefs = client.list_briefs()["items"]
    if not briefs:
        st.info("No weekly briefs generated yet. Phase 9 (APScheduler replay automation) will populate historical weekly briefs.")
        return
    for b in briefs:
        with st.expander(f"{b['week_start']} → {b['week_end']}: {b['headline']}"):
            st.markdown(b["summary_md"])


def _page_quality(client: ControlTowerClient) -> None:
    st.header("Quality & Operations Health")
    q = client.get_quality()
    t = q["tagging"]
    ev = q["eval_csv"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total LLM Tags", t["total_tags"])
    c2.metric("Verified Quotes", f"{t['verified_quotes']} / {t['complaint_tags']}")
    c3.metric("Rejected Quotes", t["rejected_quotes"])
    c4.metric("Human Eval CSV", f"{ev['labeled']} / {ev['total']}")

    if ev["labeled"] == 0:
        st.info("Precision/recall metrics are intentionally blank until you hand-label `data/eval/labeling_sample.csv`.")

    st.subheader("Cached LLM Token Usage & Estimated Paid Cost")
    if q["llm_usage"]:
        st.dataframe(pd.DataFrame(q["llm_usage"]), use_container_width=True)
    else:
        st.info("No cached LLM calls recorded yet.")

    st.subheader("Ingestion & Job Runs")
    if q["ingestion_runs"]:
        st.dataframe(pd.DataFrame(q["ingestion_runs"]), use_container_width=True)
    if q["job_runs"]:
        st.dataframe(pd.DataFrame(q["job_runs"]), use_container_width=True)
    else:
        st.caption("No scheduled replay jobs run yet (Phase 9).")


def main() -> None:
    st.set_page_config(page_title="Consumer Voice Control Tower", layout="wide")
    _load_css()

    if "token" not in st.session_state:
        _login_view()
        return

    user = st.session_state["user"]
    client = ControlTowerClient(API_BASE_URL, token=st.session_state["token"])

    with st.sidebar:
        st.title("Control Tower")
        st.caption(f"Signed in as **{user['display_name']}** (`{user['role']}`)")
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Products",
                "Alert Investigation",
                "Tickets & History",
                "Weekly Brief",
                "Quality",
            ],
        )
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()

    _render_banner()

    try:
        if page == "Overview":
            _page_overview(client)
        elif page == "Products":
            _page_products(client)
        elif page == "Alert Investigation":
            _page_investigations(client, user)
        elif page == "Tickets & History":
            _page_tickets(client)
        elif page == "Weekly Brief":
            _page_briefs(client)
        elif page == "Quality":
            _page_quality(client)
    except APIError as exc:
        if exc.status_code == 401:
            st.warning("Session expired. Please sign in again.")
            st.session_state.clear()
            st.rerun()
        st.error(f"Backend error ({exc.status_code}): {exc.detail}")
    except Exception as exc:  # noqa: BLE001 - friendly connection error state
        st.error(f"Unable to reach FastAPI backend at {API_BASE_URL}: {exc}")


if __name__ == "__main__":
    main()
