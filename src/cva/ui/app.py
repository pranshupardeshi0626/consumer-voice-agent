"""Consumer Voice Control Tower — 100% native Streamlit + Plotly UI.

Strict constraints enforced by automated tests:
- Calls FastAPI ONLY (zero psycopg / sqlalchemy / DB imports).
- Zero custom HTML, CSS, or JavaScript (pure native Streamlit widgets only).
- Real reviews only: Amazon Reviews 2023 plus anything the user imports.
"""

from __future__ import annotations

import os
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cva.ui.api_client import APIError, ControlTowerClient

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
ACCENT_TEAL = "#0F766E"
ACCENT_TEAL_LIGHT = "#14B8A6"
MUTED_SLATE = "#64748B"
AMBER = "#D97706"

FEEDBACK_LABELS = {"real": "Yes, real", "false_alarm": "False alarm", "unsure": "Unsure"}

STATUS_BADGES = {
    "open": "🔵 Open",
    "approved": "✅ Approved",
    "rejected": "⛔ Rejected",
    "needs_evidence": "❓ Needs Evidence",
    "ticket_created": "🎫 Ticket Created",
    "supported": "✅ Supported",
    "action_recommended": "✅ Action Recommended",
    "insufficient_evidence": "❓ Insufficient Evidence",
    "pass": "✅ Passed",
    "revise": "↺ Revise",
    "critical": "🛑 Critical",
    "high": "▲ High",
    "warning": "● Warning",
    "medium": "◆ Medium",
    "low": "○ Low",
    "none": "—",
}

CHART_CONFIG = {"displayModeBar": False}

IMPORT_TEMPLATE = (
    "product_id,product_title,brand,upc,review_date,rating,review_title,review_text,external_id\n"
)

COMPLAINT_LABELS = {
    "safety_illness": "Safety / Illness",
    "expired_stale": "Expired / Stale",
    "packaging_damage": "Packaging Damage",
    "quality_taste": "Quality / Taste",
    "wrong_missing_item": "Wrong / Missing Item",
    "other_complaint": "Other Complaint",
    "no_complaint": "No Complaint",
}


def badge(value: str | None) -> str:
    if not value:
        return "—"
    return STATUS_BADGES.get(value.lower(), value.replace("_", " ").title())


def human_complaint(value: str | None) -> str:
    if not value:
        return "—"
    return COMPLAINT_LABELS.get(value, value.replace("_", " ").title())


def signal_strength(p_value: float | None) -> str:
    """Plain-language label for how unlikely a spike is to be chance."""
    if p_value is None:
        return "Review every report"
    if p_value < 0.01:
        return "Strong"
    return "Moderate" if p_value < 0.05 else "Weak, may be chance"


def _style_chart(fig: go.Figure, *, height: int = 320, y_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 16, "r": 16, "t": 22, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        xaxis={"showgrid": False, "zeroline": False},
        yaxis={
            "showgrid": True,
            "gridcolor": "rgba(148,163,184,0.22)",
            "zeroline": False,
            "title": y_title,
        },
        font={"size": 12},
    )
    return fig


def _render_banner() -> None:
    st.info(
        "🕒 Amazon sample data ends in September 2023. Import your own reviews for current results."
    )


def _metric_card(col: st.delta_generator.DeltaGenerator, label: str, value: str, note: str) -> None:
    with col, st.container(border=True):
        st.metric(label, value)
        st.caption(note)


def _login_view() -> None:
    _, center, _ = st.columns([1, 1.5, 1])
    with center:
        st.title("Consumer Voice Control Tower")
        st.caption("Grocery complaint detection, verified evidence, and human-approved ticketing.")
        _render_banner()
        with st.container(border=True):
            st.markdown("👀 **Viewer:** read-only &nbsp;&nbsp;|&nbsp;&nbsp; ✅ **Approver:** investigate, decide & create tickets")
            with st.form("login_form"):
                email = st.text_input("Email", placeholder="approver@example.com")
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Copy password from local .env",
                )
                submitted = st.form_submit_button(
                    "Sign in",
                    type="primary",
                    width="stretch",
                )
        st.caption(
            "Use the seeded demo accounts in local `.env` (`viewer@example.com` or "
            "`approver@example.com`). Do not enter personal passwords."
        )
        if submitted:
            client = ControlTowerClient(API_BASE_URL)
            try:
                res = client.login(email, password)
            except APIError as exc:
                st.error(f"Sign-in failed ({exc.status_code}): {exc.detail}")
                return
            except Exception as exc:  # noqa: BLE001 - friendly connection error state
                st.error(f"Could not reach FastAPI backend at {API_BASE_URL}: {exc}")
                return
            st.session_state["token"] = res["access_token"]
            st.session_state["user"] = res["user"]
            st.rerun()


def _page_overview(client: ControlTowerClient, user: dict) -> None:
    st.title("Overview")
    st.caption("Snapshot across all monitored products.")
    data = client.get_overview()
    k = data["kpis"]

    c1, c2, c3, c4 = st.columns(4)
    _metric_card(c1, "Open Alerts", f"{k['open_alerts']:,}", "Waiting for review")
    _metric_card(c2, "Products Monitored", f"{k['products_monitored']}", f"{k['products_with_upc']} with UPC")
    _metric_card(c3, "LLM-Tagged Reviews", f"{k['tagged_reviews']:,}", f"of {k['total_reviews']:,} total")
    qv = f"{k['quote_verified_pct']:.1f}%" if k["quote_verified_pct"] is not None else "n/a"
    _metric_card(c4, "Verified Quotes", qv, f"{k['complaint_tags']:,} checked")

    left, right = st.columns([1.25, 1.0])
    with left:
        st.subheader("Monthly Review & Low-Rating Trend")
        st.caption("Latest 24 months with reviews. Amazon sample volume drops after March 2023.")
        trend = data["monthly_trend"]
        if not trend:
            st.info("No monthly review data available yet.")
        else:
            df = pd.DataFrame(trend)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df["month"],
                    y=df["total_reviews"],
                    name="All reviews",
                    line={"color": MUTED_SLATE, "width": 2},
                    fill="tozeroy",
                    fillcolor="rgba(100,116,139,0.10)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df["month"],
                    y=df["low_rating_1_2"],
                    name="1–2★ reviews",
                    line={"color": ACCENT_TEAL_LIGHT, "width": 3},
                    mode="lines+markers",
                )
            )
            _style_chart(fig, height=320, y_title="Reviews")
            st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)

    with right:
        st.subheader("Top Complaint Types")
        st.caption("Counts from verified LLM tagging of 1–3★ reviews.")
        top_types = data["top_complaint_types"]
        if not top_types:
            st.info("No complaint tags yet.")
        else:
            df_t = pd.DataFrame(top_types)
            df_t["label"] = df_t["complaint_type"].map(human_complaint)
            df_t = df_t.sort_values("count", ascending=True)
            fig_t = px.bar(
                df_t,
                x="count",
                y="label",
                orientation="h",
                text="count",
                color_discrete_sequence=[ACCENT_TEAL],
            )
            fig_t.update_traces(textposition="outside", cliponaxis=False)
            _style_chart(fig_t, height=320)
            fig_t.update_layout(
                showlegend=False,
                hovermode="y unified",
                yaxis={"title": ""},
                xaxis={"title": "Tagged reviews"},
            )
            st.plotly_chart(fig_t, width="stretch", config=CHART_CONFIG)

    st.subheader("Active Alerts Queue")
    f1, f2, f3, f4 = st.columns([1, 1, 1.3, 1.4])
    sev_choice = f1.selectbox("Severity", ["All", "critical", "high", "warning"])
    stat_choice = f2.selectbox(
        "Status", ["All", "open", "approved", "rejected", "needs_evidence", "ticket_created"]
    )
    hide_cold = f3.checkbox("Hide new issues (zero baseline)", value=False)
    search_q = f4.text_input("Search brand / ASIN", placeholder="e.g. Twinings")

    alerts = client.list_alerts(
        status=None if stat_choice == "All" else stat_choice,
        severity=None if sev_choice == "All" else sev_choice,
        hide_cold_start=hide_cold,
    )["items"]
    if search_q.strip():
        q_low = search_q.strip().lower()
        alerts = [
            a
            for a in alerts
            if q_low in (a.get("brand") or "").lower()
            or q_low in (a.get("product_title") or "").lower()
            or q_low in (a.get("parent_asin") or "").lower()
            or q_low in (a.get("complaint_type") or "").lower()
        ]

    # Critical first, then spikes unlikely to be chance. The rest stay newest first.
    alerts.sort(
        key=lambda a: 0 if a["alert_severity"] == "critical" else 1 if (a["p_value"] or 1) < 0.05 else 2
    )

    if not alerts:
        st.info("No alerts match your current filters.")
        return

    rows = [
        {
            "Alert #": a["alert_id"],
            "Month": a["period_month"][:7],
            "Severity": badge(a["alert_severity"]),
            "Brand": a["brand"] or "—",
            "Complaint": human_complaint(a["complaint_type"]),
            "Count / Total": f"{a['complaint_count']} / {a['total_reviews']}",
            "Share": f"{a['complaint_share'] * 100:.1f}%",
            "3m Base": f"{a['baseline_avg_count']:.2f}",
            "Rise": "New (0 base)" if a["is_cold_start"] else f"{a['relative_rise'] * 100:+.0f}%",
            "Signal": signal_strength(a["p_value"]),
            "Investigation": f"#{a['latest_investigation_id']}" if a.get("latest_investigation_id") else "None",
            "Status": badge(a["status"]),
            "Was It Real?": FEEDBACK_LABELS.get(a["feedback"], "Not reviewed"),
        }
        for a in alerts
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Signal compares this month with the 3 months before using an exact test: strong means "
        "under a 1% chance of a rise this large if nothing had changed, moderate under 5%."
    )

    # Direct Alert -> Investigation action (approver only; enforced server-side)
    with st.container(border=True):
        is_approver = user.get("role") == "approver"
        alert_opts = {
            f"Alert #{a['alert_id']} · {a['period_month'][:7]} · {a['brand'] or a['parent_asin']} · "
            f"{human_complaint(a['complaint_type'])} ({badge(a['alert_severity'])})": a["alert_id"]
            for a in alerts
        }
        chosen_alert_id = alert_opts[st.selectbox("Launch AI investigation for alert", list(alert_opts.keys()))]
        if not is_approver:
            st.caption("Read-only `viewer` role — running an investigation requires `approver` (403 server-side).")
        if st.button("Investigate Selected Alert", type="primary", disabled=not is_approver):
            _run_investigation(client, chosen_alert_id)

        with st.form("feedback_form", clear_on_submit=True):
            st.markdown("**Was this alert a real problem?** Your answers measure how accurate alerts are.")
            verdict = st.radio(
                "Verdict",
                list(FEEDBACK_LABELS),
                format_func=FEEDBACK_LABELS.get,
                horizontal=True,
                disabled=not is_approver,
            )
            note = st.text_input("Note (optional)", max_chars=2000, disabled=not is_approver)
            if st.form_submit_button("Save Feedback", disabled=not is_approver):
                client.give_feedback(chosen_alert_id, verdict, note)
                st.success(f"Saved for alert #{chosen_alert_id}: {FEEDBACK_LABELS[verdict]}.")


def _run_investigation(client: ControlTowerClient, alert_id: int) -> None:
    """Queue an investigation and follow it. The job continues even if the user leaves."""
    try:
        job = client.investigate_alert(alert_id)
        if job["already_active"]:
            st.info("This alert already has an investigation in progress. Following that one.")
        with st.spinner("Investigating. You can leave this page and the work will continue."):
            deadline = time.monotonic() + 180
            job = client.get_job(job["job_id"])
            while job["status"] in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(2)
                job = client.get_job(job["job_id"])
    except APIError as exc:
        st.error(f"Could not start the investigation ({exc.status_code}): {exc.detail}")
        return
    if job["status"] == "completed":
        st.session_state["selected_investigation_id"] = job["investigation_id"]
        st.success(
            f"Investigation #{job['investigation_id']} is ready. "
            "Open **Alert Investigation** in the sidebar to review it."
        )
    elif job["status"] == "failed":
        st.error(f"Investigation failed: {job['error_message']}")
    else:
        note = f" Last problem: {job['error_message']}" if job["error_message"] else ""
        st.info(f"Still working. The result will appear under **Alert Investigation**.{note}")


def _page_products(client: ControlTowerClient) -> None:
    st.title("Products")
    st.caption("Monthly review history, complaint mix, openFDA recall links, and side-by-side comparison.")
    items = client.list_products()["items"]
    if not items:
        st.info("No products ingested yet.")
        return

    options = {
        f"{p['brand'] or '—'} — {p['title'][:58]} ({p['parent_asin']})": p["parent_asin"]
        for p in items
    }
    asin = options[st.selectbox("Select product", list(options.keys()))]
    detail = client.get_product(asin)
    prod = detail["product"]
    recalls = detail["recalls"]
    matched_n = sum(1 for r in recalls if r["applies_to_product"])
    contextual_n = len(recalls) - matched_n

    with st.container(border=True):
        st.subheader(prod["title"])
        st.caption(
            f"Brand: {prod['brand'] or 'Unknown'}  |  ASIN: `{prod['parent_asin']}`  |  "
            f"UPC: `{prod['upc'] or 'Not listed'}`  |  "
            f"FDA Matched: **{matched_n}**  |  FDA Contextual Only: **{contextual_n}**"
        )

    c1, c2, c3, c4 = st.columns(4)
    _metric_card(c1, "Ingested Reviews", f"{prod['selected_reviews']:,}", "All history")
    _metric_card(c2, "Active Months", f"{prod['active_months']}", "Months w/ reviews")
    avg_s = f"{prod['average_rating']:.2f} ★" if prod["average_rating"] is not None else "n/a"
    _metric_card(c3, "Catalog Rating", avg_s, "Amazon metadata")
    price_s = f"${prod['price']:.2f}" if prod["price"] is not None else "n/a"
    _metric_card(c4, "Listed Price", price_s, "May be null")

    left, right = st.columns([1.25, 1.0])
    with left:
        st.subheader("Monthly Volume (Last 36 Active Months)")
        trend = detail["monthly_trend"]
        if trend:
            df = pd.DataFrame(trend)
            fig = go.Figure()
            fig.add_bar(
                x=df["month"],
                y=df["total_reviews"],
                name="Total reviews",
                marker_color="rgba(100,116,139,0.45)",
            )
            fig.add_bar(x=df["month"], y=df["low_rating_1_2"], name="1–2★ reviews", marker_color=ACCENT_TEAL)
            fig.update_layout(barmode="overlay")
            _style_chart(fig, height=310, y_title="Reviews")
            st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)
        else:
            st.info("No monthly history found.")

    with right:
        st.subheader("Complaint Breakdown (Tagged)")
        bd = detail["complaint_breakdown"]
        if bd:
            df_b = pd.DataFrame(bd)
            df_b["label"] = df_b["complaint_type"].map(human_complaint)
            df_b = df_b.sort_values("count", ascending=True)
            fig_b = px.bar(
                df_b,
                x="count",
                y="label",
                orientation="h",
                text="count",
                color_discrete_sequence=[ACCENT_TEAL],
            )
            fig_b.update_traces(textposition="outside", cliponaxis=False)
            _style_chart(fig_b, height=310)
            fig_b.update_layout(showlegend=False, hovermode="y unified", yaxis={"title": ""}, xaxis={"title": "Count"})
            st.plotly_chart(fig_b, width="stretch", config=CHART_CONFIG)
        else:
            st.info("No LLM complaint tags yet for this product.")

    st.subheader("openFDA Food Enforcement Records")
    st.caption("Never linked as applying unless UPC or strong brand + distinctive product tokens match.")
    if not recalls:
        st.info("No openFDA enforcement records returned for this brand.")
    else:
        contextual = [r for r in recalls if not r["applies_to_product"]]
        if len(contextual) > 10:
            st.caption(f"Showing the 10 newest of {len(contextual)} contextual-only records.")
        for rec in [r for r in recalls if r["applies_to_product"]] + contextual[:10]:
            with st.container(border=True):
                if rec["applies_to_product"]:
                    st.error(f"✅ **VERIFIED MATCH — applies** | `{rec['source_id']}` | {rec['classification'] or '—'} | {rec['recall_initiation_date'] or '—'}")
                else:
                    st.markdown(f"ℹ️ **Contextual only — does NOT apply** | `{rec['source_id']}` | {rec['classification'] or '—'} | {rec['recall_initiation_date'] or '—'}")
                st.caption(f"Why: {rec['match_reason']}")
                st.caption((rec["product_description"] or "")[:240])

    st.subheader("Side-by-Side Comparison")
    other_label = st.selectbox("Compare with", list(options.keys()), index=min(1, len(options) - 1))
    other_asin = options[other_label]
    if other_asin == asin:
        st.caption("Pick a different second product to compare.")
    else:
        comp = client.compare_products([asin, other_asin])["items"]
        display_df = pd.DataFrame(
            {
                "Product": [f"{c['brand'] or '—'} ({c['parent_asin']})" for c in comp],
                "Total Reviews": [c["selected_reviews"] for c in comp],
                "Active Months": [c["active_months"] for c in comp],
                "Avg Rating": [c["average_rating"] for c in comp],
                "Tagged Complaints": [c["tagged_complaints"] for c in comp],
                "Verified FDA": [c["matched_fda_recalls"] for c in comp],
                "Contextual FDA": [c["contextual_fda_recalls"] for c in comp],
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

        fig_c = go.Figure()
        fig_c.add_bar(name="Tagged complaints", x=display_df["Product"], y=display_df["Tagged Complaints"], marker_color=ACCENT_TEAL)
        fig_c.add_bar(name="Contextual FDA recalls", x=display_df["Product"], y=display_df["Contextual FDA"], marker_color=MUTED_SLATE)
        _style_chart(fig_c, height=260, y_title="Count")
        st.plotly_chart(fig_c, width="stretch", config=CHART_CONFIG)


def _page_investigations(client: ControlTowerClient, user: dict) -> None:
    st.title("Alert Investigation")
    st.caption("Review the AI finding, verbatim evidence quotes, and check results, then record your human decision.")
    invs = client.list_investigations()["items"]
    if not invs:
        st.info("No investigations yet. Launch one from **Overview → Active Alerts Queue**.")
        return

    inv_options = {
        f"#{i['investigation_id']} · {i['brand'] or i['parent_asin']} · "
        f"{human_complaint(i['complaint_type'])} · {badge(i['status'])}": i["investigation_id"]
        for i in invs
    }
    labels = list(inv_options.keys())
    default_idx = 0
    preferred_id = st.session_state.get("selected_investigation_id")
    if preferred_id is not None:
        for idx, lbl in enumerate(labels):
            if inv_options[lbl] == preferred_id:
                default_idx = idx
                break

    chosen_id = inv_options[st.selectbox("Select investigation", labels, index=default_idx)]
    data = client.get_investigation(chosen_id)
    inv = data["investigation"]
    rec = inv["recommendation"] or {}
    chk = inv["checker"] or {}
    findings = inv["findings"] or {}

    main_col, side_col = st.columns([2.0, 1.0])
    with main_col:
        with st.container(border=True):
            st.subheader(rec.get("headline") or f"Investigation #{inv['investigation_id']}")
            st.caption(
                f"{inv['product_title']} (`{inv['parent_asin']}`)  |  "
                f"Outcome: **{badge(rec.get('outcome'))}**  |  "
                f"Urgency: **{badge(rec.get('urgency'))}**  |  "
                f"Owner: **{rec.get('owner_team') or '—'}**"
            )
            st.info(f"**Recommended Action:** {rec.get('recommended_action') or '—'}")
            if rec.get("rationale"):
                st.caption(f"Rationale: {rec['rationale']}")

        if findings.get("recall_assessment"):
            st.info(f"**openFDA Recall Check:** {findings['recall_assessment']}")

        for cav in rec.get("caveats") or []:
            st.caption(f"• {cav}")

        st.subheader("Cited Evidence Quotes")
        ev = data["evidence_reviews"]
        if not ev:
            st.info("No cited review records attached.")
        else:
            for r in ev:
                with st.container(border=True):
                    v_label = "✅ Verified verbatim" if r["quote_verified"] else "⚠️ Quote unverified"
                    st.markdown(
                        f"`{r['source_id']}` · **{r['rating']:.0f}★** · {r['review_month']} · "
                        f"{human_complaint(r['complaint_type'])} · {v_label}"
                    )
                    st.markdown(f"> {r['exact_quote'] or r['text'][:220]}")
                    for photo in r["photos"]:
                        if not photo["problem_visible"]:
                            note = "📷 No problem visible"
                        elif photo["complaint_type"] == r["complaint_type"]:
                            note = "📷 Photo shows the same problem"
                        else:
                            note = f"📷 Photo shows {human_complaint(photo['complaint_type'])}"
                        st.caption(f"{note}: {photo['description']} (AI description)")
                        st.link_button("Open Photo", photo["url"])

        st.subheader("Checks & Objections")
        if chk.get("ai_reviewed", True):  # Older investigations always had a second AI review
            st.caption("Checked by code and by a second AI agent.")
        else:
            st.caption("Checked by code. If a check fails, the AI agent must fix its draft or lose its action.")
        issues = chk.get("issues") or []
        if issues:
            st.warning(f"Verdict: **{badge(chk.get('verdict'))}** — {len(issues)} issue(s) flagged")
            for iss in issues:
                st.write(f"• {iss}")
        else:
            show = st.success if chk.get("verdict") == "pass" else st.warning
            show(f"Verdict: **{badge(chk.get('verdict'))}** — All cited IDs and recall claims passed checks.")

    with side_col:
        st.subheader("Human Decision Gate")
        is_approver = user.get("role") == "approver"
        if not is_approver:
            st.warning("Read-only `viewer` role. Decisions require `approver` (enforced server-side with `403`).")

        with st.form(f"decision_form_{chosen_id}"):
            decision = st.radio(
                "Your decision",
                ["approved", "rejected", "needs_evidence"],
                format_func=badge,
                disabled=not is_approver,
            )
            comment = st.text_area(
                "Reviewer comment (optional)",
                placeholder="Reason for approving, rejecting, or requesting more evidence",
                disabled=not is_approver,
            )
            create_tkt = st.checkbox(
                "Create gated ticket if approved",
                value=True,
                disabled=not is_approver,
            )
            submit = st.form_submit_button(
                "Record Decision",
                type="primary",
                disabled=not is_approver,
                width="stretch",
            )
        if submit and is_approver:
            try:
                appr = client.submit_decision(chosen_id, decision, comment)
                st.success(f"Saved {badge(appr['decision'])} (Approval #{appr['approval_id']}).")
                if decision == "approved" and create_tkt:
                    tkt = client.create_ticket(approval_id=appr["approval_id"])
                    st.success(f"Ticket #{tkt['ticket_id']} ready (already existed: {tkt['already_existed']}).")
                st.rerun()
            except APIError as exc:
                st.error(f"Rejected by backend ({exc.status_code}): {exc.detail}")

        st.subheader("Agent Step Timeline")
        for step in inv.get("trace") or []:
            with st.container(border=True):
                node = str(step.get("node", "")).title()
                extra = ""
                if "verdict" in step:
                    extra = f" · {badge(step['verdict'])}"
                elif "outcome" in step:
                    extra = f" · {badge(step['outcome'])}"
                st.markdown(f"**Step {step.get('step')}: {node}**{extra}")
                st.caption(f"Tokens: {step.get('input_tokens', 0):,} in / {step.get('output_tokens', 0):,} out")

        if data.get("approvals"):
            st.subheader("Decision Log")
            for a in data["approvals"]:
                msg = f"{badge(a['decision'])} by `{a['decided_by']}` on {a['decided_at'][:16].replace('T', ' ')}"
                if a.get("comment"):
                    msg += f" — “{a['comment']}”"
                st.caption(msg)


def _page_tickets(client: ControlTowerClient) -> None:
    st.title("Tickets & Decision History")
    st.caption("Every ticket links 1-to-1 to a verified latest human approval record.")
    tab1, tab2 = st.tabs(["🎫 Tickets", "🗂 Decision History"])
    with tab1:
        tickets = client.list_tickets()["items"]
        if not tickets:
            st.info("No tickets yet. Approve an investigation as `approver` to create one.")
        else:
            rows = [
                {
                    "Ticket #": t["ticket_id"],
                    "Approval #": t["approval_id"],
                    "Product": f"{t['parent_asin']} — {(t['product_title'] or '')[:42]}",
                    "Title": t["title"],
                    "Priority": badge(t["priority"]),
                    "Owner": t["owner_team"] or "—",
                    "Due": t["due_date"] or "—",
                    "Status": badge(t["status"]),
                    "Sources": ", ".join(t.get("cited_sources") or []),
                }
                for t in tickets
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with tab2:
        approvals = client.list_approvals()["items"]
        if not approvals:
            st.info("No human approval decisions recorded yet.")
        else:
            rows_a = [
                {
                    "Approval #": a["approval_id"],
                    "Investigation #": a["investigation_id"],
                    "Decision": badge(a["decision"]),
                    "Reviewer": a["decided_by"],
                    "Source": a["decision_source"],
                    "Comment": a.get("comment") or "—",
                    "Decided At": a["decided_at"][:19].replace("T", " "),
                }
                for a in approvals
            ]
            st.dataframe(pd.DataFrame(rows_a), width="stretch", hide_index=True)


def _page_briefs(client: ControlTowerClient) -> None:
    st.title("Weekly Brief")
    st.caption("Deterministic weekly digests from the APScheduler historical replay (Jan–Sep 2023).")
    briefs = client.list_briefs()["items"]
    if not briefs:
        st.info("No weekly briefs generated yet.")
        return

    months = sorted({b["period_month"][:7] for b in briefs}, reverse=True)
    selected_month = st.selectbox("Filter by replayed month", ["All months", *months])
    shown = briefs if selected_month == "All months" else [b for b in briefs if b["period_month"].startswith(selected_month)]

    for b in shown:
        stats = b.get("stats") or {}
        with st.expander(
            f"📅 {b['week_start']} → {b['week_end']}  ·  "
            f"{stats.get('total_reviews', 0)} reviews ({stats.get('low_rating_1_2', 0)} at 1–2★)  ·  "
            f"{stats.get('month_alert_count', 0)} monthly alerts"
        ):
            st.markdown(b["summary_md"])


def _page_import(client: ControlTowerClient, user: dict) -> None:
    st.title("Import Reviews")
    st.caption("Add your own reviews from a CSV file. Importing the same file twice adds nothing.")
    if user.get("role") != "approver":
        st.warning("Only an approver can import reviews.")
    else:
        with st.expander("File format"):
            st.markdown(
                "**Required columns:** `product_id`, `product_title`, `review_date` (YYYY-MM-DD), "
                "`rating` (1 to 5), `review_text`\n\n"
                "**Optional columns:** `brand` and `upc` (needed for recall checks), `review_title`, "
                "`external_id`, `verified_purchase`, `photo_urls` (up to 3 links, separated by spaces)\n\n"
                "Save as UTF-8 CSV, up to 10,000 rows. Leave out customer names. Other columns are "
                "ignored, and emails and phone numbers inside reviews are removed."
            )
            st.download_button(
                "Download Template", IMPORT_TEMPLATE, "review_import_template.csv", "text/csv"
            )
        source = st.text_input("Source name", value="csv_upload", help="For example: shopify")
        upload = st.file_uploader("CSV file", type=["csv"])
        if upload:
            content = upload.getvalue()
            try:
                check = client.import_csv(
                    content, source=source, filename=upload.name, dry_run=True
                )
            except APIError as exc:
                st.error(f"This file cannot be imported: {exc.detail}")
            else:
                st.info(
                    f"{check['valid']:,} valid reviews for {check['products']:,} products, "
                    f"{check['rejected']:,} rows with problems."
                )
                if check["ignored_columns"]:
                    st.caption(f"Ignored columns: {', '.join(check['ignored_columns'])}")
                if check["errors"]:
                    st.dataframe(pd.DataFrame(check["errors"]), width="stretch", hide_index=True)
                st.caption(
                    f"The text of up to {check['reviews_for_ai']:,} reviews rated 1 to 3 stars will "
                    "be sent to your AI provider, within the daily budget."
                )
                if st.button("Import Valid Reviews", type="primary", disabled=not check["valid"]):
                    done = client.import_csv(
                        content, source=source, filename=upload.name, dry_run=False
                    )
                    st.success(
                        f"Added {done['inserted']:,} reviews ({done['duplicates']:,} already "
                        "existed). Alerts appear on the Overview page after processing."
                    )

    st.subheader("Recent Imports")
    batches = client.list_imports()["items"]
    if not batches:
        st.info("Nothing imported yet.")
        return
    rows = [
        {
            "Import #": b["batch_id"],
            "Source": b["source"],
            "File": b["filename"] or "—",
            "Added": b["inserted"],
            "Duplicates": b["duplicates"],
            "Rejected": b["rejected"],
            "Status": (
                "Processing"
                if not b["processed_at"]
                else f"Done, {b['untagged']} could not be tagged"
                if b["untagged"]
                else "Done"
            ),
            "Imported": b["created_at"][:16].replace("T", " "),
        }
        for b in batches
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _page_quality(client: ControlTowerClient) -> None:
    st.title("Quality & Operations")
    st.caption("Real measured quote grounding, eval status, LLM token usage, and pipeline runs.")
    q = client.get_quality()
    t = q["tagging"]
    ev = q["eval_csv"]
    total_cost = sum(float(u["est_paid_cost_usd"]) for u in q["llm_usage"])

    c1, c2, c3, c4 = st.columns(4)
    _metric_card(c1, "Total LLM Tags", f"{t['total_tags']:,}", f"{t['complaint_tags']:,} complaints")
    qv = f"{t['quote_verified_pct']:.1f}%" if t["quote_verified_pct"] is not None else "n/a"
    _metric_card(c2, "Quote Verified Rate", qv, f"{t['rejected_quotes']} rejected")
    _metric_card(c3, "Human Eval CSV", f"{ev['labeled']} / {ev['total']}", "Hand-labeled")
    _metric_card(c4, "Est. Paid Cost", f"${total_cost:.2f}", "Free tier = $0.00")

    if ev["labeled"] == 0:
        st.info(
            "Precision & recall are pending human labels. Run `python scripts/label_cli.py` to label "
            "`data/eval/labeling_sample.csv`, then `scripts/score_eval.py` compares LLM vs. keyword baseline."
        )

    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("Quote Grounding Audit")
        if t["complaint_tags"] > 0:
            fig_q = go.Figure(
                data=[
                    go.Pie(
                        labels=["Verified verbatim", "Rejected (not in review)"],
                        values=[t["verified_quotes"], t["rejected_quotes"]],
                        hole=0.62,
                        marker={"colors": [ACCENT_TEAL, AMBER]},
                        textinfo="value+percent",
                    )
                ]
            )
            _style_chart(fig_q, height=280)
            fig_q.update_layout(hovermode="closest")
            st.plotly_chart(fig_q, width="stretch", config=CHART_CONFIG)
        else:
            st.info("No complaint tags yet.")

    with right:
        st.subheader("Cached LLM Usage")
        if q["llm_usage"]:
            usage_rows = [
                {
                    "Model": u["model"],
                    "Cached Batches": u["cached_batches"],
                    "Input Tokens": f"{u['input_tokens']:,}",
                    "Output Tokens": f"{u['output_tokens']:,}",
                    "Est. Paid Cost (USD)": f"${u['est_paid_cost_usd']:.4f}",
                }
                for u in q["llm_usage"]
            ]
            st.dataframe(pd.DataFrame(usage_rows), width="stretch", hide_index=True)
        else:
            st.info("No cached LLM calls recorded yet.")

    spend = q["ai_spend"]
    st.subheader("AI Spending (Last 30 Days)")
    st.caption(
        f"Today: ${spend['today_usd']:.4f} of the ${spend['daily_budget_usd']:.2f} daily budget (UTC). "
        "Estimated at paid rates. Embedding tokens are approximate."
    )
    if spend["last_30_days"]:
        spend_rows = [
            {
                "Task": u["task_name"].replace("_", " ").title(),
                "Calls": u["calls"],
                "Input Tokens": f"{u['input_tokens']:,}",
                "Output Tokens": f"{u['output_tokens']:,}",
                "Est. Cost (USD)": f"${u['est_cost_usd']:.4f}",
            }
            for u in spend["last_30_days"]
        ]
        st.dataframe(pd.DataFrame(spend_rows), width="stretch", hide_index=True)
    else:
        st.info("No AI calls recorded yet. Calls made before cost tracking was added are not listed.")

    st.subheader("Alert Accuracy (Human Feedback)")
    if q["alert_feedback"]:
        fb_rows = []
        for f in q["alert_feedback"]:
            judged = f["real"] + f["false_alarm"]
            fb_rows.append(
                {
                    "Complaint": human_complaint(f["complaint_type"]),
                    "Real": f["real"],
                    "False Alarm": f["false_alarm"],
                    "Unsure": f["unsure"],
                    "Real Rate": f"{100 * f['real'] / judged:.0f}%" if judged else "—",
                    "Enough to Tune?": "Yes" if judged >= 20 else f"{20 - judged} more needed",
                }
            )
        st.dataframe(pd.DataFrame(fb_rows), width="stretch", hide_index=True)
        st.caption("Adjust the ALERT_ settings only for types with at least 20 judged alerts.")
    else:
        st.info("No feedback yet. Judge alerts from the Overview page.")

    st.subheader("Slack Deliveries")
    if q["notifications"]:
        st.dataframe(pd.DataFrame(q["notifications"]), width="stretch", hide_index=True)
    else:
        st.info("Nothing sent yet. Set SLACK_WEBHOOK_URL in `.env` to turn this on.")

    st.subheader("Ingestion Runs")
    if q["ingestion_runs"]:
        ing_rows = [
            {
                "Run #": r["run_id"],
                "Status": badge(r["status"]),
                "Reviews Scanned": f"{r['reviews_scanned']:,}",
                "Duplicates Dropped": f"{r['duplicates_dropped']:,}",
                "Reviews Loaded": f"{r['reviews_loaded']:,}",
                "Started": r["started_at"][:19].replace("T", " "),
            }
            for r in q["ingestion_runs"]
        ]
        st.dataframe(pd.DataFrame(ing_rows), width="stretch", hide_index=True)

    st.subheader("Scheduled Replay Job Runs")
    if q["job_runs"]:
        job_rows = [
            {
                "Job #": j["job_run_id"],
                "Name": j["job_name"],
                "Status": badge(j["status"]),
                "Attempts": j["attempts"],
                "Duration (ms)": j["duration_ms"],
                "Error": j["error_message"] or "—",
                "Started": j["started_at"][:19].replace("T", " "),
            }
            for j in q["job_runs"]
        ]
        st.dataframe(pd.DataFrame(job_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Consumer Voice Control Tower",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "token" not in st.session_state:
        _login_view()
        return

    user = st.session_state["user"]
    client = ControlTowerClient(API_BASE_URL, token=st.session_state["token"])

    with st.sidebar:
        st.title("Control Tower")
        st.caption("Grocery QA")
        page = st.radio(
            "Navigate",
            [
                "Overview",
                "Products",
                "Alert Investigation",
                "Tickets & History",
                "Weekly Brief",
                "Import Reviews",
                "Quality",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        role_icon = "✅" if user["role"] == "approver" else "👀"
        st.markdown(f"**{user['display_name']}**  \n{role_icon} Role: `{user['role']}`")
        if st.button("Sign out", width="stretch"):
            st.session_state.clear()
            st.rerun()

    _render_banner()

    try:
        if page == "Overview":
            _page_overview(client, user)
        elif page == "Products":
            _page_products(client)
        elif page == "Alert Investigation":
            _page_investigations(client, user)
        elif page == "Tickets & History":
            _page_tickets(client)
        elif page == "Weekly Brief":
            _page_briefs(client)
        elif page == "Import Reviews":
            _page_import(client, user)
        elif page == "Quality":
            _page_quality(client)
    except APIError as exc:
        if exc.status_code == 401:
            st.warning("Your session expired. Please sign in again.")
            st.session_state.clear()
            st.rerun()
        st.error(f"Backend error ({exc.status_code}): {exc.detail}")
    except Exception as exc:  # noqa: BLE001 - friendly connection error state
        st.error(f"Unable to reach FastAPI backend at {API_BASE_URL}: {exc}")


if __name__ == "__main__":
    main()
