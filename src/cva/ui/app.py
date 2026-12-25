"""Consumer Voice Control Tower — Streamlit + Plotly UI (calls FastAPI ONLY; zero DB access)."""

from __future__ import annotations

import html
import os
from pathlib import Path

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
CRIMSON = "#DC2626"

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


def _safe(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def _load_css() -> None:
    css_path = Path(__file__).with_name("styles.css")
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _style_chart(fig: go.Figure, *, height: int = 330, y_title: str = "") -> go.Figure:
    """Apply clean, theme-agnostic B2B SaaS styling (readable in both light & dark mode)."""
    fig.update_layout(
        height=height,
        margin={"l": 16, "r": 16, "t": 22, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        xaxis={"showgrid": False, "zeroline": False},
        yaxis={"showgrid": True, "gridcolor": "rgba(148,163,184,0.22)", "zeroline": False, "title": y_title},
        font={"size": 12},
    )
    return fig


def _kpi_card(label: str, value: str, note: str) -> str:
    return (
        '<div class="cva-kpi">'
        f'<div class="cva-kpi-label">{_safe(label)}</div>'
        f'<div class="cva-kpi-value">{_safe(value)}</div>'
        f'<div class="cva-kpi-note">{_safe(note)}</div>'
        "</div>"
    )


def _render_kpi_row(cards: list[tuple[str, str, str]]) -> None:
    """Render equal-width, equal-height KPI cards using a single responsive CSS Grid."""
    inner = "".join(_kpi_card(label, value, note) for label, value, note in cards)
    st.markdown(f'<div class="cva-kpi-grid">{inner}</div>', unsafe_allow_html=True)


def _render_banner(
    text: str = "Historical replay: Amazon Reviews 2023 dataset ends in September 2023 (not live monitoring).",
) -> None:
    st.markdown(
        f'<div class="cva-banner"><span>🕒</span><span><strong>{_safe(text)}</strong></span></div>',
        unsafe_allow_html=True,
    )


def _login_view() -> None:
    _, center, _ = st.columns([1.15, 1.5, 1.15])
    with center:
        st.markdown(
            '<div class="cva-hero">'
            '<div class="cva-brand-title">Consumer Voice Control Tower</div>'
            '<div class="cva-brand-sub">Grocery complaint detection, verified evidence, and human-approved ticketing.</div>'
            '<span class="cva-pill">👀 Viewer: read-only</span>'
            '<span class="cva-pill">✅ Approver: decide &amp; ticket</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        _render_banner("Historical replay: data ends in September 2023 (not live monitoring).")

        with st.form("login_form"):
            email = st.text_input("Email", placeholder="approver@example.com")
            password = st.text_input("Password", type="password", placeholder="Copy password from local .env")
            submitted = st.form_submit_button("Sign in to Control Tower", type="primary", use_container_width=True)

        st.caption(
            "Use the seeded demo accounts in your local `.env` (`viewer@example.com` or "
            "`approver@example.com`). Do not enter real personal passwords."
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


def _page_overview(client: ControlTowerClient) -> None:
    st.title("Overview")
    st.markdown(
        '<div class="cva-section-caption">Executive snapshot across the 30 monitored grocery products (real Amazon Reviews 2023 data).</div>',
        unsafe_allow_html=True,
    )
    data = client.get_overview()
    k = data["kpis"]

    qv = f"{k['quote_verified_pct']:.1f}%" if k["quote_verified_pct"] is not None else "n/a"
    _render_kpi_row(
        [
            ("Open Alerts", f"{k['open_alerts']:,}", "Waiting for human review"),
            (
                "Products Monitored",
                f"{k['products_monitored']}",
                f"{k['products_with_upc']} of {k['products_monitored']} with UPC",
            ),
            (
                "LLM-Tagged Reviews",
                f"{k['tagged_reviews']:,}",
                f"of {k['total_reviews']:,} ingested reviews",
            ),
            (
                "Verified Quotes",
                qv,
                f"{k['complaint_tags']:,} complaints checked",
            ),
        ]
    )

    st.write("")
    left, right = st.columns([1.25, 1.0])
    with left:
        st.subheader("Monthly Review & Low-Rating Trend")
        st.markdown(
            '<div class="cva-section-caption">Notice how total review volume tapers off after March 2023 as the dataset ends.</div>',
            unsafe_allow_html=True,
        )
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
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Top Complaint Types")
        st.markdown(
            '<div class="cva-section-caption">Counts from verified LLM tagging (Jan–Sep 2023, 1–3★ reviews).</div>',
            unsafe_allow_html=True,
        )
        top_types = data["top_complaint_types"]
        if not top_types:
            st.info("No complaint tags yet. Run Phase 2 tagging to populate this chart.")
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
            fig_t.update_layout(showlegend=False, hovermode="y unified", yaxis={"title": ""}, xaxis={"title": "Tagged reviews"})
            st.plotly_chart(fig_t, use_container_width=True)

    st.subheader("Active Alerts Queue")
    st.markdown(
        '<div class="cva-section-caption">Raised deterministically when count ≥ 5, rise ≥ 50%, and complaint share rises ≥ 5 percentage points vs. the prior 3 calendar months.</div>',
        unsafe_allow_html=True,
    )
    f1, f2, f3 = st.columns([1, 1, 2])
    sev_choice = f1.selectbox("Filter severity", ["All", "critical", "high", "warning"])
    stat_choice = f2.selectbox("Filter status", ["All", "open", "approved", "rejected", "needs_evidence", "ticket_created"])
    search_q = f3.text_input("Search brand, product, or ASIN", placeholder="e.g. Twinings, SweetLeaf, Slim Jim")

    alerts = client.list_alerts(
        status=None if stat_choice == "All" else stat_choice,
        severity=None if sev_choice == "All" else sev_choice,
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

    if not alerts:
        st.info("No alerts match your current filters.")
    else:
        rows = []
        for a in alerts:
            rise_str = "New (0 base)" if a["relative_rise"] is None else f"+{a['relative_rise'] * 100:.0f}%"
            rows.append(
                {
                    "Month": a["period_month"][:7],
                    "Severity": badge(a["alert_severity"]),
                    "Brand": a["brand"] or "—",
                    "Product": (a["product_title"] or "")[:48],
                    "Complaint": human_complaint(a["complaint_type"]),
                    "Count / Total": f"{a['complaint_count']} / {a['total_reviews']}",
                    "Share": f"{a['complaint_share'] * 100:.1f}%",
                    "3m Baseline": f"{a['baseline_avg_count']:.2f}",
                    "Change": rise_str,
                    "Status": badge(a["status"]),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "Tip: `2023-01` alerts show `New (0 base)` because tagging begins in January 2023 "
            "(cold-start baseline). `2023-02` and `2023-03` alerts reflect true multi-month rises."
        )


def _page_products(client: ControlTowerClient) -> None:
    st.title("Products")
    st.markdown(
        '<div class="cva-section-caption">Inspect one product’s monthly history, complaint mix, openFDA recall links, and compare it against another SKU.</div>',
        unsafe_allow_html=True,
    )
    items = client.list_products()["items"]
    if not items:
        st.info("No products ingested yet.")
        return

    options = {
        f"{p['brand'] or '—'} — {p['title'][:58]} ({p['parent_asin']})": p["parent_asin"]
        for p in items
    }
    asin = options[st.selectbox("Select product to inspect", list(options.keys()))]
    detail = client.get_product(asin)
    prod = detail["product"]
    recalls = detail["recalls"]
    matched_n = sum(1 for r in recalls if r["applies_to_product"])
    contextual_n = len(recalls) - matched_n

    st.markdown(
        '<div class="cva-hero">'
        f'<div class="cva-brand-title">{_safe(prod["title"])}</div>'
        f'<div class="cva-brand-sub">{_safe(prod["brand"] or "Unknown brand")} · '
        f'<span class="cva-source-id">{_safe(prod["parent_asin"])}</span></div>'
        f'<span class="cva-pill">UPC: {_safe(prod["upc"] or "Not listed")}</span>'
        f'<span class="cva-pill">FDA Verified Matches: {matched_n}</span>'
        f'<span class="cva-pill">FDA Contextual Only: {contextual_n}</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    avg_s = f"{prod['average_rating']:.2f} ★" if prod["average_rating"] is not None else "n/a"
    price_s = f"${prod['price']:.2f}" if prod["price"] is not None else "n/a"
    _render_kpi_row(
        [
            ("Ingested Reviews", f"{prod['selected_reviews']:,}", "Across all history"),
            ("Active Months", f"{prod['active_months']}", "Months with ≥1 review"),
            ("Catalog Rating", avg_s, "From Amazon metadata"),
            ("Listed Price", price_s, "Null on 63% of catalog"),
        ]
    )

    st.write("")
    left, right = st.columns([1.25, 1.0])
    with left:
        st.subheader("Monthly Volume (Last 36 Active Months)")
        trend = detail["monthly_trend"]
        if trend:
            df = pd.DataFrame(trend)
            fig = go.Figure()
            fig.add_bar(x=df["month"], y=df["total_reviews"], name="Total reviews", marker_color="rgba(100,116,139,0.45)")
            fig.add_bar(x=df["month"], y=df["low_rating_1_2"], name="1–2★ reviews", marker_color=ACCENT_TEAL)
            fig.update_layout(barmode="overlay")
            _style_chart(fig, height=310, y_title="Reviews")
            st.plotly_chart(fig, use_container_width=True)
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
            st.plotly_chart(fig_b, use_container_width=True)
        else:
            st.info("No LLM complaint tags yet for this product.")

    st.subheader("openFDA Food Enforcement Records")
    st.markdown(
        '<div class="cva-section-caption">We never claim a recall applies to a product unless UPC or strong brand + product tokens match.</div>',
        unsafe_allow_html=True,
    )
    if not recalls:
        st.info("No openFDA enforcement records linked to this product.")
    else:
        for rec in recalls:
            if rec["applies_to_product"]:
                icon_txt, cls = "✅ VERIFIED MATCH — applies to this product", "cva-card cva-card-crit"
            else:
                icon_txt, cls = "ℹ️ Contextual only — does NOT apply to this product", "cva-card"
            st.markdown(
                f'<div class="{cls}">'
                f'<strong>{icon_txt}</strong> &nbsp; '
                f'<span class="cva-source-id">{_safe(rec["source_id"])}</span> &nbsp; '
                f'<span class="cva-pill">{_safe(rec["classification"] or "Unclassified")}</span>'
                f'<span class="cva-pill">{_safe(rec["recall_initiation_date"] or "—")}</span>'
                f'<div style="font-size:0.86rem;margin-top:0.45rem;"><strong>Why:</strong> {_safe(rec["match_reason"])}</div>'
                f'<div style="font-size:0.82rem;color:#64748B;margin-top:0.25rem;">{_safe((rec["product_description"] or "")[:220])}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    st.subheader("Side-by-Side Product Comparison")
    other_label = st.selectbox(
        "Compare with",
        list(options.keys()),
        index=min(1, len(options) - 1),
    )
    other_asin = options[other_label]
    if other_asin == asin:
        st.caption("Pick a different second product to compare.")
    else:
        comp = client.compare_products([asin, other_asin])["items"]
        comp_df = pd.DataFrame(comp)
        display_df = pd.DataFrame(
            {
                "Product": [f"{c['brand'] or '—'} ({c['parent_asin']})" for c in comp],
                "Total Reviews": [c["selected_reviews"] for c in comp],
                "Active Months": [c["active_months"] for c in comp],
                "Avg Rating": [c["average_rating"] for c in comp],
                "Tagged Complaints": [c["tagged_complaints"] for c in comp],
                "Verified FDA Recalls": [c["matched_fda_recalls"] for c in comp],
                "Contextual FDA Recalls": [c["contextual_fda_recalls"] for c in comp],
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        fig_c = go.Figure()
        fig_c.add_bar(
            name="Tagged complaints",
            x=display_df["Product"],
            y=display_df["Tagged Complaints"],
            marker_color=ACCENT_TEAL,
        )
        fig_c.add_bar(
            name="Contextual FDA recalls",
            x=display_df["Product"],
            y=display_df["Contextual FDA Recalls"],
            marker_color=MUTED_SLATE,
        )
        _style_chart(fig_c, height=260, y_title="Count")
        st.plotly_chart(fig_c, use_container_width=True)
        _ = comp_df


def _page_investigations(client: ControlTowerClient, user: dict) -> None:
    st.title("Alert Investigation")
    st.markdown(
        '<div class="cva-section-caption">Review the multi-agent finding, cited verbatim quotes, Checker audit, and record your human decision.</div>',
        unsafe_allow_html=True,
    )
    invs = client.list_investigations()["items"]
    if not invs:
        st.info("No investigations yet. Run `scripts/run_investigation.py` on a real alert to generate one.")
        return

    inv_options = {
        f"#{i['investigation_id']} · {i['brand'] or i['parent_asin']} · {human_complaint(i['complaint_type'])} · {badge(i['status'])}": i[
            "investigation_id"
        ]
        for i in invs
    }
    chosen_id = inv_options[st.selectbox("Select investigation", list(inv_options.keys()))]
    data = client.get_investigation(chosen_id)
    inv = data["investigation"]
    rec = inv["recommendation"] or {}
    chk = inv["checker"] or {}
    findings = inv["findings"] or {}

    main_col, side_col = st.columns([2.05, 1.0])
    with main_col:
        headline_txt = rec.get("headline") or f"Investigation #{inv['investigation_id']}"
        st.markdown(
            '<div class="cva-hero">'
            f'<div class="cva-brand-title">{_safe(headline_txt)}</div>'
            f'<div class="cva-brand-sub">{_safe(inv["product_title"])} · '
            f'<span class="cva-source-id">{_safe(inv["parent_asin"])}</span></div>'
            f'<span class="cva-pill">{_safe(badge(rec.get("outcome")))}</span>'
            f'<span class="cva-pill">Urgency: {_safe(badge(rec.get("urgency")))}</span>'
            f'<span class="cva-pill">Owner: {_safe(rec.get("owner_team") or "—")}</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="cva-card cva-card-accent">'
            "<strong>Recommended Action</strong>"
            f'<div style="margin-top:0.35rem;font-size:0.95rem;">{_safe(rec.get("recommended_action") or "—")}</div>'
            f'<div style="margin-top:0.45rem;font-size:0.84rem;color:#64748B;">{_safe(rec.get("rationale") or "")}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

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
                v_label = "✅ Verified verbatim" if r["quote_verified"] else "⚠️ Quote unverified"
                card_cls = "cva-card cva-card-accent" if r["quote_verified"] else "cva-card cva-card-warn"
                quote_txt = r["exact_quote"] or r["text"][:220]
                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<span class="cva-source-id">{_safe(r["source_id"])}</span> &nbsp; '
                    f'<strong>{r["rating"]:.0f}★</strong> · {_safe(r["review_month"])} · '
                    f'{_safe(human_complaint(r["complaint_type"]))} · {v_label}'
                    f'<div class="cva-quote">“{_safe(quote_txt)}”</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        st.subheader("Checker Audit & Objections")
        issues = chk.get("issues") or []
        if issues:
            st.warning(f"Verdict: **{badge(chk.get('verdict'))}** — {len(issues)} issue(s) flagged")
            for iss in issues:
                st.write(f"• {iss}")
        else:
            st.success(f"Verdict: **{badge(chk.get('verdict'))}** — Every cited source ID and recall claim passed code + LLM checks.")

    with side_col:
        st.subheader("Human Decision Gate")
        is_approver = user.get("role") == "approver"
        if not is_approver:
            st.warning(
                "You are signed in as **`viewer`** (read-only). Only an **`approver`** can submit decisions "
                "or create tickets — enforced server-side by FastAPI (`403`)."
            )

        with st.form(f"decision_form_{chosen_id}"):
            decision = st.radio(
                "Your decision",
                ["approved", "rejected", "needs_evidence"],
                format_func=badge,
                disabled=not is_approver,
            )
            comment = st.text_area(
                "Reviewer comment (optional)",
                placeholder="Why are you approving, rejecting, or requesting more evidence?",
                disabled=not is_approver,
            )
            create_tkt = st.checkbox(
                "Create gated ticket immediately if approved",
                value=True,
                disabled=not is_approver,
            )
            submit = st.form_submit_button(
                "Record Decision",
                type="primary",
                disabled=not is_approver,
                use_container_width=True,
            )
        if submit and is_approver:
            try:
                appr = client.submit_decision(chosen_id, decision, comment)
                st.success(f"Saved {badge(appr['decision'])} (Approval #{appr['approval_id']}).")
                if decision == "approved" and create_tkt:
                    tkt = client.create_ticket(
                        approval_id=appr["approval_id"],
                        title=rec.get("headline") or f"Action for {inv['parent_asin']}",
                        body=rec.get("recommended_action") or "Follow up on investigation findings.",
                        priority=rec.get("urgency") or "medium",
                        cited_sources=rec.get("cited_sources") or [],
                    )
                    st.success(f"Ticket #{tkt['ticket_id']} ready (already existed: {tkt['already_existed']}).")
                st.rerun()
            except APIError as exc:
                st.error(f"Rejected by backend ({exc.status_code}): {exc.detail}")

        st.subheader("Agent Step Timeline")
        for step in inv.get("trace") or []:
            node = str(step.get("node", "")).title()
            in_tok = step.get("input_tokens", 0)
            out_tok = step.get("output_tokens", 0)
            extra = ""
            if "verdict" in step:
                extra = f" · Verdict: {badge(step['verdict'])}"
            elif "outcome" in step:
                extra = f" · {badge(step['outcome'])}"
            st.markdown(
                f'<div class="cva-step"><strong>Step {step.get("step")}: {_safe(node)}</strong>{_safe(extra)}'
                f'<div style="color:#64748B;font-size:0.78rem;">Tokens: {in_tok:,} in / {out_tok:,} out</div></div>',
                unsafe_allow_html=True,
            )

        if data.get("approvals"):
            st.subheader("Decision Log")
            for a in data["approvals"]:
                st.caption(
                    f"{badge(a['decision'])} by `{a['decided_by']}` on {a['decided_at'][:16].replace('T', ' ')}"
                    + (f" — “{a['comment']}”" if a.get("comment") else "")
                )


def _page_tickets(client: ControlTowerClient) -> None:
    st.title("Tickets & Decision History")
    st.markdown(
        '<div class="cva-section-caption">Every ticket is linked 1-to-1 to a human approval record. Agents can never create approvals.</div>',
        unsafe_allow_html=True,
    )
    tab1, tab2 = st.tabs(["🎫 Tickets", "🗂 Decision History"])
    with tab1:
        tickets = client.list_tickets()["items"]
        if not tickets:
            st.info(
                "No tickets yet. Open **Alert Investigation** as an `approver` and approve an investigation "
                "to create the first gated ticket."
            )
        else:
            rows = [
                {
                    "Ticket #": t["ticket_id"],
                    "Approval #": t["approval_id"],
                    "Product": f"{t['parent_asin']} — {(t['product_title'] or '')[:42]}",
                    "Title": t["title"],
                    "Priority": badge(t["priority"]),
                    "Status": badge(t["status"]),
                    "Sources": ", ".join(t.get("cited_sources") or []),
                }
                for t in tickets
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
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
            st.dataframe(pd.DataFrame(rows_a), use_container_width=True, hide_index=True)


def _page_briefs(client: ControlTowerClient) -> None:
    st.title("Weekly Brief")
    st.markdown(
        '<div class="cva-section-caption">Deterministic weekly digests generated by the APScheduler historical replay (Jan–Sep 2023).</div>',
        unsafe_allow_html=True,
    )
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


def _page_quality(client: ControlTowerClient) -> None:
    st.title("Quality & Operations")
    st.markdown(
        '<div class="cva-section-caption">Real measured tagging accuracy, quote grounding, token usage, estimated cost, and pipeline runs.</div>',
        unsafe_allow_html=True,
    )
    q = client.get_quality()
    t = q["tagging"]
    ev = q["eval_csv"]
    total_cost = sum(float(u["est_paid_cost_usd"]) for u in q["llm_usage"])

    qv = f"{t['quote_verified_pct']:.1f}%" if t["quote_verified_pct"] is not None else "n/a"
    _render_kpi_row(
        [
            ("Total LLM Tags", f"{t['total_tags']:,}", f"{t['complaint_tags']:,} complaints"),
            ("Quote Verified Rate", qv, f"{t['rejected_quotes']} altered rejected"),
            ("Human Eval CSV", f"{ev['labeled']} / {ev['total']}", "Hand-labeled ground truth"),
            ("Est. Paid Cost", f"${total_cost:.2f}", "Free tier actual = $0.00"),
        ]
    )

    if ev["labeled"] == 0:
        st.info(
            "**Precision & Recall pending human labels:** Fill in `data/eval/labeling_sample.csv` and run "
            "`scripts/score_eval.py` — no fake metrics are ever shown here."
        )

    st.write("")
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
            st.plotly_chart(fig_q, use_container_width=True)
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
            st.dataframe(pd.DataFrame(usage_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No cached LLM calls recorded yet.")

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
        st.dataframe(pd.DataFrame(ing_rows), use_container_width=True, hide_index=True)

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
        st.dataframe(pd.DataFrame(job_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No scheduled replay jobs run yet.")


def main() -> None:
    st.set_page_config(
        page_title="Consumer Voice Control Tower",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _load_css()

    if "token" not in st.session_state:
        _login_view()
        return

    user = st.session_state["user"]
    client = ControlTowerClient(API_BASE_URL, token=st.session_state["token"])

    with st.sidebar:
        st.markdown(
            '<div class="cva-brand-title">Consumer Voice</div>'
            '<div class="cva-brand-sub">Control Tower · Grocery QA</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigate",
            [
                "Overview",
                "Products",
                "Alert Investigation",
                "Tickets & History",
                "Weekly Brief",
                "Quality",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        role_icon = "✅" if user["role"] == "approver" else "👀"
        st.markdown(f"**{_safe(user['display_name'])}**  \n{role_icon} Role: `{user['role']}`")
        st.caption("Historical replay · Data ends Sep 2023")
        if st.button("Sign out", use_container_width=True):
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
            st.warning("Your session expired. Please sign in again.")
            st.session_state.clear()
            st.rerun()
        st.error(f"Backend error ({exc.status_code}): {exc.detail}")
    except Exception as exc:  # noqa: BLE001 - friendly connection error state
        st.error(f"Unable to reach FastAPI backend at {API_BASE_URL}: {exc}")


if __name__ == "__main__":
    main()
