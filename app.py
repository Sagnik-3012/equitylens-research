"""EquityLens — Equity Research Dashboard with Proprietary EFQRS & EFSD Analytics."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from equitylens.pipeline import fetch_market_quote_bundle, fetch_statements_and_analyze

st.set_page_config(
    page_title="EquityLens | Equity Research & Quality Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, os.getenv(name, default)) or "").strip()
    except Exception:
        return str(os.getenv(name, default) or "").strip()


API_KEYS = {
    "FINCRUX_API_KEY": _secret("FINCRUX_API_KEY"),
    "FMP_API_KEY": _secret("FMP_API_KEY"),
    "FINNHUB_API_KEY": _secret("FINNHUB_API_KEY"),
}
LOCAL_PROWESS_DB = Path("private_data/equitylens_prowess_optional.sqlite")


@st.cache_data(ttl=120, show_spinner=False)
def cached_market_quote(query: str, market: str, keys_tuple: tuple[tuple[str, str], ...]):
    return fetch_market_quote_bundle(query=query, market=market, keys=dict(keys_tuple), range_str="1y")


@st.cache_data(ttl=86400, show_spinner=False)
def cached_financial_bundle(
    query: str,
    market: str,
    frequency: str,
    basis: str,
    limit: int,
    keys_tuple: tuple[tuple[str, str], ...],
):
    return fetch_statements_and_analyze(
        query=query,
        market=market,
        frequency=frequency,
        basis=basis,
        limit=limit,
        keys=dict(keys_tuple),
        local_prowess_db=LOCAL_PROWESS_DB if LOCAL_PROWESS_DB.exists() else None,
    )


def _currency_prefix(currency: str) -> str:
    return {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(str(currency or "").upper(), "")


def _format_metric_value(val: float | None, fmt: str, unit_label: str = "₹ crore") -> str:
    if val is None or pd.isna(val):
        return "—"
    if fmt == "pct":
        return f"{val:.2f}%"
    if fmt == "ratio":
        return f"{val:.2f}x"
    if "₹" in unit_label or "inr" in unit_label.lower():
        return f"₹{val:,.1f} Cr"
    if "usd" in unit_label.lower():
        return f"${val:,.1f}M"
    return f"{val:,.2f}"


def _trajectory_badge(direction: str) -> str:
    d = str(direction or "").lower()
    if d == "improving":
        return "🟢 Improving"
    if d == "weakening":
        return "🔴 Weakening"
    if d == "stable":
        return "🟡 Stable"
    if "quarterly" in d:
        return "ℹ️ Annual-only item"
    return "⚪ Insufficient data"


def _score_color(score: float | None, inverse: bool = False) -> str:
    if score is None:
        return "#94a3b8"
    if not inverse:
        if score >= 80:
            return "#16a34a"
        if score >= 65:
            return "#22c55e"
        if score >= 50:
            return "#eab308"
        if score >= 35:
            return "#f97316"
        return "#dc2626"
    # Inverse color scale for divergence (lower = better)
    if score < 25:
        return "#16a34a"
    if score < 50:
        return "#eab308"
    if score < 75:
        return "#f97316"
    return "#dc2626"


def _build_markdown_report(company_title: str, exchange_tag: str, stmt_bundle, active_quote, quote_provider: str) -> str:
    lines = [
        f"# EquityLens Research Report — {company_title} ({exchange_tag})",
        "",
        f"- **Frequency:** {stmt_bundle.frequency.title()} | **Basis:** {stmt_bundle.basis.title()} | **Unit:** {stmt_bundle.unit_label}",
    ]
    if active_quote and active_quote.get("price") is not None:
        pfx = _currency_prefix(active_quote.get("currency", ""))
        lines.append(f"- **Market Price:** {pfx}{active_quote['price']:,.2f} ({quote_provider} · {active_quote.get('timestamp', '')})")
    lines.append("")

    if not stmt_bundle.is_financial:
        efqrs = stmt_bundle.efqrs or {}
        efsd = stmt_bundle.efsd or {}
        det = stmt_bundle.deterioration or {}
        lines.append("## Proprietary EquityLens Scores")
        lines.append(f"- **EFQRS (Financial Quality & Resilience):** {efqrs.get('score', 'N/A')} / 100 — {efqrs.get('band', 'N/A')}")
        lines.append(f"- **EFSD (Cross-Statement Signal Divergence):** {efsd.get('score', 'N/A')} / 100 — {efsd.get('band', 'N/A')}")
        lines.append(f"- **Deterioration Watchlist:** {det.get('watchlist_tier', 'N/A')} ({det.get('trigger_count', 0)}/5 conditions active)")
        lines.append("")
        lines.append("### EFQRS Component Breakdown")
        for c in efqrs.get("components", []):
            sc = f"{c['score']:.1f}/100" if c.get("score") is not None else "N/A"
            lines.append(f"- **{c['name']} ({int(c['weight']*100)}%):** {sc} — {c.get('evidence', '')}")
        lines.append("")
        lines.append("### EFSD Divergence Signals")
        for s in efsd.get("signals", []):
            sc = f"{s['score']:.1f}/100 ({s['status']})" if s.get("score") is not None else "N/A"
            z_txt = f", Z={s['z_score']:+.2f}" if s.get("z_score") is not None else ""
            lines.append(f"- **{s['name']}:** {sc}{z_txt} — {s.get('evidence', '')}")
        lines.append("")
    else:
        lines.append("> **Note:** Financial-sector issuer detected (Bank/NBFC/Insurance). Non-financial EFQRS/EFSD scoring is withheld.")
        lines.append("")

    if stmt_bundle.trajectories:
        lines.append("## Directional Trajectories")
        for k, v in stmt_bundle.trajectories.items():
            lines.append(f"- **{k}:** {v['direction']} ({v['detail']})")
        lines.append("")

    analysis = stmt_bundle.analysis or {}
    if analysis:
        lines.append(f"## Analyst Assessment — {analysis.get('stance', '')}")
        lines.append(analysis.get("summary", ""))
        lines.append("")
        if analysis.get("positives"):
            lines.append("### Positive Signals")
            for p in analysis["positives"]:
                lines.append(f"- {p}")
            lines.append("")
        if analysis.get("concerns"):
            lines.append("### Concerns & Limitations")
            for c in analysis["concerns"]:
                lines.append(f"- {c}")
            lines.append("")
        if analysis.get("recommendations"):
            lines.append("### Recommended Analyst Follow-Up")
            for r in analysis["recommendations"]:
                lines.append(f"- {r}")
            lines.append("")

    lines.append("---")
    lines.append("*Disclaimer: EFQRS and EFSD are heuristic analytical screening tools, not credit ratings, fraud determinations, or investment advice.*")
    return "\n".join(lines)


# ------------------------------------------------------------------
# SIDEBAR CONTROLS
# ------------------------------------------------------------------
with st.sidebar:
    st.title("📈 EquityLens")
    st.caption("EFQRS Quality · EFSD Divergence · Financial Due Diligence")

    with st.form("lookup_form"):
        market_label = st.selectbox(
            "Market universe",
            ["India (NSE/BSE)", "US / Global"],
            index=0,
            help="Prevents ticker collisions like TCS (Tata Consultancy Services vs The Container Store).",
        )
        market_code = "india" if market_label.startswith("India") else "global"
        placeholder = "INFY, TCS, RELIANCE, ITC, 500209" if market_code == "india" else "AAPL, MSFT, NVDA"
        query_input = st.text_input(
            "Ticker, company name, or BSE code",
            value=st.session_state.get("eq_query", ""),
            placeholder=placeholder,
        )
        frequency_label = st.radio("Reporting frequency", ["Annual", "Quarterly"], horizontal=True)
        basis_label = st.radio(
            "Accounting basis (India)",
            ["Consolidated", "Standalone"],
            horizontal=True,
            help="Falls back automatically if a company reports only standalone or consolidated statements.",
        )
        limit_val = st.slider(
            "Periods to retrieve",
            3,
            12,
            8,
            help="Use 6–10 annual periods so cumulative ECI (3–5Y), Operating Consistency (OC), and EFSD historical Z-scores have rich coverage.",
        )
        submitted = st.form_submit_button("Analyse Company", type="primary", use_container_width=True)

    if st.button("Refresh data (clear cache)", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("**Data provider status**")
    st.caption("🟢 Screener.in (India statements · no key)")
    st.caption("🟢 Yahoo Finance (Quotes, 1Y charts & backup · no key)")
    st.caption(f"{'🟢' if API_KEYS['FINCRUX_API_KEY'] else '⚪'} Fincrux API (India backup · 24h cached)")
    st.caption(f"{'🟢' if API_KEYS['FMP_API_KEY'] else '⚪'} FMP API (Global primary / India backup)")
    st.caption(f"{'🟢' if API_KEYS['FINNHUB_API_KEY'] else '⚪'} Finnhub API (Global quotes / paid fundamentals)")
    if LOCAL_PROWESS_DB.exists():
        st.caption("🟢 CMIE Prowess (local private SQLite)")

if submitted and query_input.strip():
    st.session_state["eq_query"] = query_input.strip()
    st.session_state["eq_market"] = market_code
    st.session_state["eq_frequency"] = frequency_label.lower()
    st.session_state["eq_basis"] = basis_label.lower()
    st.session_state["eq_limit"] = limit_val

if "eq_query" not in st.session_state:
    st.title("EquityLens — Financial Quality & Divergence Intelligence")
    st.info(
        "**What this dashboard does:** EquityLens is a first-pass research and due-diligence workbench built for "
        "**equity, credit, and forensic analysts** reviewing Indian NSE/BSE (and global) non-financial companies. "
        "Before you spend hours reading a 300-page annual report, it tests whether a company's reported growth "
        "is backed by real cash flows and a resilient balance sheet—and flags where the financial statements contradict one another."
    )
    g_cols = st.columns(4)
    g_cols[0].markdown(
        "**1. EFQRS (0–100)**  \n"
        "*Financial Quality & Resilience*  \n"
        "Higher = stronger. Scores growth coherence, 3–5Y cash conversion, debt stress resistance, capital efficiency, and margin stability."
    )
    g_cols[1].markdown(
        "**2. EFSD (0–100)**  \n"
        "*Cross-Statement Divergence*  \n"
        "Lower = better alignment. Flags when P&L growth is contradicted by falling CFO, surging receivables, asset bloat, or rising debt."
    )
    g_cols[2].markdown(
        "**3. 4 Trajectories**  \n"
        "*Directional Momentum*  \n"
        "Tracks whether Growth, Cash Conversion, Leverage, and Operating Margin are **Improving**, **Stable**, or **Weakening**."
    )
    g_cols[3].markdown(
        "**4. Deterioration Watchlist (Y_t)**  \n"
        "*Early-Warning Triggers*  \n"
        "Monitors 5 fundamental breakdown rules. **No Buy/Sell ratings or stock-price tips**—designed purely for analyst triage."
    )
    st.markdown("#### Pick a sample NSE stock to explore, or enter any ticker in the sidebar:")
    quick_cols = st.columns(4)
    for col, sample in zip(quick_cols, ["INFY", "TCS", "RELIANCE", "ITC"]):
        if col.button(f"Analyse {sample} (NSE)", use_container_width=True):
            st.session_state["eq_query"] = sample
            st.session_state["eq_market"] = "india"
            st.session_state["eq_frequency"] = "annual"
            st.session_state["eq_basis"] = "consolidated"
            st.session_state["eq_limit"] = 8
            st.rerun()
    st.stop()

active_query = st.session_state["eq_query"]
active_market = st.session_state.get("eq_market", "india")
active_freq = st.session_state.get("eq_frequency", "annual")
active_basis = st.session_state.get("eq_basis", "consolidated")
active_limit = int(st.session_state.get("eq_limit", 8))
keys_tuple = tuple(sorted(API_KEYS.items()))

with st.spinner(f"Fetching market data, financial statements, and computing EFQRS/EFSD for {active_query}..."):
    quote_bundle = cached_market_quote(active_query, active_market, keys_tuple)
    stmt_bundle = cached_financial_bundle(
        active_query, active_market, active_freq, active_basis, active_limit, keys_tuple
    )

company_title = (
    stmt_bundle.company_name
    if stmt_bundle.company_name and stmt_bundle.company_name != stmt_bundle.resolved.base
    else (quote_bundle.company_name or stmt_bundle.resolved.base)
)
active_quote = quote_bundle.quote or stmt_bundle.fallback_quote
quote_provider = quote_bundle.provider if quote_bundle.quote else (
    active_quote.get("provider", "Unavailable") if active_quote else "Unavailable"
)

# ------------------------------------------------------------------
# HEADER & MARKET SNAPSHOT
# ------------------------------------------------------------------
exchange_tag = (
    f"{stmt_bundle.resolved.base}.{stmt_bundle.resolved.exchange}"
    if stmt_bundle.resolved.exchange
    else stmt_bundle.resolved.base
)
st.title(f"{company_title}")
meta_parts = [f"Ticker: **{exchange_tag}**", f"Frequency: **{active_freq.title()}**"]
if stmt_bundle.resolved.market == "india":
    meta_parts.append(f"Basis: **{stmt_bundle.basis.title()}**")
meta_parts.append(f"Unit: **{stmt_bundle.unit_label}**")
if stmt_bundle.sector_text:
    meta_parts.append(f"Sector: **{stmt_bundle.sector_text}**")
st.caption(" · ".join(meta_parts))

if stmt_bundle.is_financial:
    st.warning(
        "**Financial Sector Issuer Detected (Bank / NBFC / Insurance):** Non-financial EFQRS, EFSD, "
        "leverage, cash-conversion, and deterioration screens are withheld because financial institutions "
        "require a dedicated banking/NBFC analytical model (NIM, GNPA, CAR, credit costs)."
    )

if active_quote:
    curr = str(active_quote.get("currency") or ("INR" if stmt_bundle.resolved.market == "india" else "USD"))
    pfx = _currency_prefix(curr)
    q_cols = st.columns(5)
    price = active_quote.get("price")
    chg = active_quote.get("change")
    chg_pct = active_quote.get("change_pct")
    delta_str = f"{chg:+.2f} ({chg_pct:+.2f}%)" if isinstance(chg, (int, float)) and isinstance(chg_pct, (int, float)) else None
    q_cols[0].metric("Market Price", f"{pfx}{price:,.2f}" if isinstance(price, (int, float)) else "—", delta_str)
    prev_c = active_quote.get("previous_close")
    q_cols[1].metric("Previous Close", f"{pfx}{prev_c:,.2f}" if isinstance(prev_c, (int, float)) else "—")
    d_high = active_quote.get("high")
    q_cols[2].metric("Day High", f"{pfx}{d_high:,.2f}" if isinstance(d_high, (int, float)) else "—")
    d_low = active_quote.get("low")
    q_cols[3].metric("Day Low", f"{pfx}{d_low:,.2f}" if isinstance(d_low, (int, float)) else "—")
    q_cols[4].metric("Quote Status", str(active_quote.get("status", "Available")))
    st.caption(
        f"Quote source: {quote_provider} · Symbol: {active_quote.get('provider_symbol', exchange_tag)} · "
        f"{active_quote.get('timestamp', '')} · {curr}"
    )
else:
    st.warning("Live/delayed market quote unavailable across configured providers. See Diagnostics tab.")

if stmt_bundle.top_ratios:
    preferred_keys = ["Market Cap", "Stock P/E", "Book Value", "ROCE", "ROE", "High / Low", "Dividend Yield"]
    shown = [(k, stmt_bundle.top_ratios[k]) for k in preferred_keys if k in stmt_bundle.top_ratios]
    if shown:
        v_cols = st.columns(min(len(shown), 6))
        for col, (k, v) in zip(v_cols, shown[:6]):
            col.metric(k, v)

# ------------------------------------------------------------------
# PROPRIETARY EXECUTIVE SCORECARD (EFQRS & EFSD SIDE-BY-SIDE)
# ------------------------------------------------------------------
st.divider()
efqrs = stmt_bundle.efqrs or {}
efsd = stmt_bundle.efsd or {}
det = stmt_bundle.deterioration or {}
trajectories = stmt_bundle.trajectories or {}

sc_cols = st.columns(3)
with sc_cols[0]:
    if stmt_bundle.is_financial:
        st.metric("EFQRS · Financial Quality & Resilience", "Withheld (Fin. Sector)")
        st.caption("Banking/NBFC scoring requires sector-specific capital & asset-quality inputs.")
    elif efqrs.get("score") is not None:
        st.metric("EFQRS · Financial Quality & Resilience", f"{efqrs['score']:.1f} / 100")
        st.caption(f"**{efqrs.get('band', '')}** · Weight coverage: {efqrs.get('coverage_pct', 0):.0f}%")
    else:
        st.metric("EFQRS · Financial Quality & Resilience", "Insufficient data")
        st.caption("Requires at least 2 scored components across historical statements.")

with sc_cols[1]:
    if stmt_bundle.is_financial:
        st.metric("EFSD · Cross-Statement Divergence", "Withheld (Fin. Sector)")
        st.caption("Non-financial cross-statement divergence is not applicable to banks/NBFCs.")
    elif efsd.get("score") is not None:
        z_txt = f" · Mean Z: {efsd['mean_z_score']:+.2f}" if efsd.get("mean_z_score") is not None else ""
        st.metric("EFSD · Cross-Statement Divergence", f"{efsd['score']:.1f} / 100")
        st.caption(f"**{efsd.get('band', '')}**{z_txt} (lower = better corroboration)")
    else:
        st.metric("EFSD · Cross-Statement Divergence", "Insufficient data")
        st.caption("Requires multi-period statements (switch to Annual for full 3-statement check).")

with sc_cols[2]:
    if stmt_bundle.is_financial:
        st.metric("Deterioration Watchlist (Y_t)", "Withheld (Fin. Sector)")
        st.caption("Non-financial deterioration triggers withheld.")
    elif det:
        st.metric("Deterioration Watchlist (Y_t)", f"{det.get('trigger_count', 0)} / 5 active")
        st.caption(f"**{det.get('watchlist_tier', '')}** · ML probability: Phase 2 (pending training panel)")
    else:
        st.metric("Deterioration Watchlist (Y_t)", "—")

if trajectories:
    t_cols = st.columns(4)
    for col, key in zip(t_cols, ["Growth", "Cash Conversion", "Leverage", "Operating Margin"]):
        t_info = trajectories.get(key, {"direction": "Insufficient data", "detail": ""})
        col.markdown(f"**{key} Trajectory**  \n{_trajectory_badge(t_info['direction'])}")
        if t_info.get("detail"):
            col.caption(t_info["detail"])

with st.expander("ℹ️ How to read this dashboard (plain-English analyst guide)", expanded=False):
    st.markdown(
        """
        **Purpose & Audience:** Designed for **equity research, credit, and forensic analysts** doing first-pass screening on non-financial companies. It tells you *how strong the business fundamentals look* and *where to dig deeper in filings*—it is **not** a Buy/Sell recommendation, target price, or short-term trading signal.

        - **EFQRS — Financial Quality & Resilience Score (0–100 · Higher is stronger):** Measures how reliably the company converts growth and capital into cash-backed financial strength (`80–100` Strong · `65–79` Above-average · `50–64` Mixed · `35–49` Weakening · `0–34` Vulnerable).
        - **EFSD — Financial Signal Divergence (0–100 · Lower is better):** Measures internal contradictions across the P&L, Cash Flow Statement, and Balance Sheet (`<25` Aligned · `25–49` Moderate friction · `50–74` Elevated divergence · `75+` High divergence).
        - **Reading EFQRS + EFSD together:**
          - **High EFQRS + Low EFSD:** High-quality compounder whose accounting profits are corroborated by cash flows and balance-sheet discipline.
          - **High EFQRS + Elevated EFSD:** Headline profitability looks strong, but working-capital build, accruals, or debt growth warrant footnote scrutiny.
          - **Low EFQRS + Elevated EFSD:** Weak fundamentals compounded by cross-statement inconsistencies—top priority for forensic/credit review.
        - **Trajectories & Deterioration Watchlist (`Y_t`):** Tracks period-over-period direction across 4 pillars and counts how many of the 5 fundamental deterioration triggers are active today. Supervised ML deterioration probabilities are intentionally withheld until calibrated on a multi-company historical panel (Phase 2).
        """
    )

# ------------------------------------------------------------------
# TABBED ANALYST WORKSPACE
# ------------------------------------------------------------------
tab_scores, tab_overview, tab_report, tab_statements, tab_forensic, tab_diag = st.tabs([
    "🎯 EFQRS & EFSD Deep-Dive",
    "📈 Market & Financial Charts",
    "📝 Research Report",
    "📑 Financial Statements",
    "🔍 Ratios & Forensic Screen",
    "⚙️ Diagnostics & Lineage",
])

# === TAB 1: EFQRS & EFSD DEEP-DIVE ===
with tab_scores:
    if stmt_bundle.is_financial:
        st.info("EFQRS, EFSD, and non-financial deterioration signals are withheld for Banks, NBFCs, and Insurers.")
    elif stmt_bundle.metrics.empty:
        st.info("No mapped financial statements available to compute EFQRS and EFSD.")
    else:
        c_left, c_right = st.columns(2)

        # Left column: EFQRS 5-Component Breakdown
        with c_left:
            st.subheader("EFQRS — Financial Quality & Resilience (0–100)")
            st.caption("How reliably is the company converting growth, accounting profits, and capital into sustainable financial strength?")
            comps = efqrs.get("components", [])
            scored_comps = [c for c in comps if c.get("score") is not None]
            if scored_comps:
                fig_efqrs = go.Figure(go.Bar(
                    x=[c["score"] for c in scored_comps],
                    y=[f"{c['name']} ({int(c['weight']*100)}%)" for c in scored_comps],
                    orientation="h",
                    marker_color=[_score_color(c["score"], inverse=False) for c in scored_comps],
                    text=[f"{c['score']:.1f}" for c in scored_comps],
                    textposition="outside",
                ))
                fig_efqrs.update_layout(
                    xaxis={"range": [0, 112], "title": "Component Score (0–100, higher = stronger)"},
                    yaxis={"autorange": "reversed"},
                    height=300,
                    margin={"l": 10, "r": 25, "t": 10, "b": 30},
                )
                st.plotly_chart(fig_efqrs, use_container_width=True)

            comp_rows = []
            for c in comps:
                comp_rows.append({
                    "Component": c["name"],
                    "Weight": f"{int(c['weight']*100)}%",
                    "Score": f"{c['score']:.1f}" if c.get("score") is not None else "N/A",
                    "Key Evidence": c.get("evidence", ""),
                })
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            with st.expander("Inspect EFQRS submetrics & methodology"):
                st.write(efqrs.get("note", ""))
                st.markdown("**Formula:** `EFQRS = 0.25·GQ + 0.25·ECI + 0.20·BSR + 0.15·CER + 0.15·OC`")
                for c in comps:
                    st.markdown(f"**{c['name']}**")
                    if c.get("submetrics"):
                        st.json(c["submetrics"])
                    else:
                        st.caption(c.get("evidence", "Unavailable"))

        # Right column: EFSD 4-Signal Cross-Statement Divergence
        with c_right:
            st.subheader("EFSD — Financial Signal Divergence (0–100)")
            st.caption("How internally inconsistent do the Income Statement, Cash Flow, and Balance Sheet appear? (Higher = greater friction)")
            sigs = efsd.get("signals", [])
            scored_sigs = [s for s in sigs if s.get("score") is not None]
            if scored_sigs:
                fig_efsd = go.Figure(go.Bar(
                    x=[s["score"] for s in scored_sigs],
                    y=[s["name"] for s in scored_sigs],
                    orientation="h",
                    marker_color=[_score_color(s["score"], inverse=True) for s in scored_sigs],
                    text=[f"{s['score']:.1f}" for s in scored_sigs],
                    textposition="outside",
                ))
                fig_efsd.update_layout(
                    xaxis={"range": [0, 112], "title": "Divergence Score (0–100, lower = better alignment)"},
                    yaxis={"autorange": "reversed"},
                    height=300,
                    margin={"l": 10, "r": 25, "t": 10, "b": 30},
                )
                st.plotly_chart(fig_efsd, use_container_width=True)

            sig_rows = []
            for s in sigs:
                sig_rows.append({
                    "Divergence Signal": s["name"],
                    "Score": f"{s['score']:.1f}" if s.get("score") is not None else "N/A",
                    "Hist. Z": f"{s['z_score']:+.2f}" if s.get("z_score") is not None else "—",
                    "Status": s.get("status", "Unavailable"),
                    "Evidence": s.get("evidence", ""),
                })
            st.dataframe(pd.DataFrame(sig_rows), use_container_width=True, hide_index=True)

            with st.expander("Inspect EFSD methodology & interpretation"):
                st.write(efsd.get("note", ""))
                st.markdown(
                    "**How to read EFQRS + EFSD together:**\n"
                    "- **High EFQRS + Low EFSD:** Strong operating quality corroborated across all three statements.\n"
                    "- **High EFQRS + Elevated EFSD:** Strong headline numbers, but check working-capital, accrual, or debt friction.\n"
                    "- **Low EFQRS + Elevated EFSD:** Weak fundamentals compounded by cross-statement inconsistencies — high research priority."
                )

        # Financial Deterioration Event Audit & Phase-2 Readiness
        st.divider()
        st.subheader("Financial Deterioration Event Monitor (Target Definition Y_t)")
        st.caption(det.get("model_status", ""))
        d_col1, d_col2 = st.columns([1, 2])
        with d_col1:
            st.markdown(f"**Latest Period Status:** {det.get('watchlist_tier', 'N/A')} ({det.get('trigger_count', 0)}/5 conditions active)")
            if det.get("latest_triggers"):
                for trig in det["latest_triggers"]:
                    st.error(f"**{trig['Condition']}:** {trig['Observed']}")
            else:
                st.success("Zero deterioration conditions triggered in the latest reporting period.")
        with d_col2:
            hist_ev = det.get("historical_events")
            if isinstance(hist_ev, pd.DataFrame) and not hist_ev.empty:
                st.markdown("**Historical Deterioration Event Log (`Y_t = 1` when ≥ 2 conditions fire)**")
                st.dataframe(hist_ev, use_container_width=True, hide_index=True)

# === TAB 2: MARKET & FINANCIAL CHARTS ===
with tab_overview:
    if not quote_bundle.price_history.empty and "Close" in quote_bundle.price_history.columns:
        st.subheader("1-Year Price History")
        hist = quote_bundle.price_history
        fig_px = go.Figure()
        fig_px.add_trace(go.Scatter(
            x=hist["Date"], y=hist["Close"], mode="lines", name="Close",
            line={"width": 2}, fill="tozeroy", fillcolor="rgba(31, 119, 180, 0.12)"
        ))
        fig_px.update_layout(
            height=300, margin={"l": 10, "r": 10, "t": 15, "b": 10},
            xaxis_title="", yaxis_title=f"Price ({active_quote.get('currency', '') if active_quote else ''})",
            hovermode="x unified",
        )
        st.plotly_chart(fig_px, use_container_width=True)

    metrics = stmt_bundle.metrics
    if not metrics.empty:
        latest = metrics.iloc[-1]
        k_cols = st.columns(5)
        k_cols[0].metric("Latest Revenue", _format_metric_value(latest.get("Revenue"), "num", stmt_bundle.unit_label))
        k_cols[1].metric("Latest Net Income", _format_metric_value(latest.get("Net income"), "num", stmt_bundle.unit_label))
        k_cols[2].metric("Operating Margin", _format_metric_value(latest.get("Operating margin %"), "pct"))
        k_cols[3].metric("Net Margin", _format_metric_value(latest.get("Net margin %"), "pct"))
        k_cols[4].metric(
            "Cumulative CFO / NI",
            "N/A (Fin.)" if stmt_bundle.is_financial else _format_metric_value(latest.get("Cumulative CFO / NI"), "ratio"),
        )

        chart_df = metrics.dropna(subset=["Period"]).copy()
        chart_df["Label"] = pd.to_datetime(chart_df["Period"]).dt.strftime("%b %Y")

        if chart_df["Revenue"].notna().any() or chart_df["Net income"].notna().any():
            st.subheader("Revenue, Net Income & Operating Margin Trend")
            fig_fin = make_subplots(specs=[[{"secondary_y": True}]])
            if chart_df["Revenue"].notna().any():
                fig_fin.add_trace(
                    go.Bar(x=chart_df["Label"], y=chart_df["Revenue"], name=f"Revenue ({stmt_bundle.unit_label})"),
                    secondary_y=False,
                )
            if chart_df["Net income"].notna().any():
                fig_fin.add_trace(
                    go.Bar(x=chart_df["Label"], y=chart_df["Net income"], name=f"Net Income ({stmt_bundle.unit_label})"),
                    secondary_y=False,
                )
            if chart_df["Operating margin %"].notna().any():
                fig_fin.add_trace(
                    go.Scatter(x=chart_df["Label"], y=chart_df["Operating margin %"], name="Operating Margin %", mode="lines+markers"),
                    secondary_y=True,
                )
            fig_fin.update_layout(barmode="group", height=340, margin={"l": 10, "r": 10, "t": 20, "b": 10}, hovermode="x unified")
            fig_fin.update_yaxes(title_text=stmt_bundle.unit_label, secondary_y=False)
            fig_fin.update_yaxes(title_text="Margin (%)", secondary_y=True)
            st.plotly_chart(fig_fin, use_container_width=True)

        if not stmt_bundle.is_financial and chart_df["Operating cash flow"].notna().any() and chart_df["Net income"].notna().any():
            st.subheader("Earnings vs Operating Cash Flow Corroboration")
            fig_cf = make_subplots(specs=[[{"secondary_y": True}]])
            fig_cf.add_trace(
                go.Bar(x=chart_df["Label"], y=chart_df["Net income"], name=f"Net Income ({stmt_bundle.unit_label})"),
                secondary_y=False,
            )
            fig_cf.add_trace(
                go.Bar(x=chart_df["Label"], y=chart_df["Operating cash flow"], name=f"Operating Cash Flow ({stmt_bundle.unit_label})"),
                secondary_y=False,
            )
            if chart_df["CFO / Net income"].notna().any():
                fig_cf.add_trace(
                    go.Scatter(x=chart_df["Label"], y=chart_df["CFO / Net income"], name="CFO / Net Income (x)", mode="lines+markers"),
                    secondary_y=True,
                )
            fig_cf.update_layout(barmode="group", height=320, margin={"l": 10, "r": 10, "t": 20, "b": 10}, hovermode="x unified")
            fig_cf.update_yaxes(title_text=stmt_bundle.unit_label, secondary_y=False)
            fig_cf.update_yaxes(title_text="CFO / NI (x)", secondary_y=True)
            st.plotly_chart(fig_cf, use_container_width=True)
    else:
        st.info("No canonical financial metrics available to chart.")

# === TAB 3: RESEARCH REPORT ===
with tab_report:
    analysis = stmt_bundle.analysis
    if analysis:
        st.subheader(analysis.get("headline", "Analyst Research Assessment"))
        st.caption(f"Stance: **{analysis.get('stance', '')}** · Latest Period: **{analysis.get('period', '')}**")
        st.write(analysis.get("summary", ""))

        col_pos, col_con = st.columns(2)
        with col_pos:
            st.markdown("### Positive Signals")
            for item in analysis.get("positives", []):
                st.write(f"• {item}")
        with col_con:
            st.markdown("### Concerns & Limitations")
            for item in analysis.get("concerns", []):
                st.write(f"• {item}")

        if analysis.get("recommendations"):
            st.markdown("### Recommended Analyst Investigation")
            for item in analysis["recommendations"]:
                st.write(f"• {item}")

        report_md = _build_markdown_report(company_title, exchange_tag, stmt_bundle, active_quote, quote_provider)
        st.download_button(
            label="Download EquityLens Research Report (.md)",
            data=report_md.encode("utf-8"),
            file_name=f"{stmt_bundle.resolved.base}_equitylens_report_{active_freq}.md",
            mime="text/markdown",
        )
    else:
        st.info("Research assessment unavailable without mapped financial statements.")

# === TAB 4: FINANCIAL STATEMENTS ===
with tab_statements:
    stmt_titles = {
        "income": "Quarterly Results" if active_freq == "quarterly" else "Profit & Loss Statement",
        "balance": "Balance Sheet",
        "cashflow": "Cash Flow Statement",
        "ratios": "Reported Ratios",
    }
    keys_to_show = ["income"] if active_freq == "quarterly" else ["income", "balance", "cashflow"]
    if "ratios" in stmt_bundle.raw_tables:
        keys_to_show.append("ratios")

    for skey in keys_to_show:
        src = stmt_bundle.sources.get(skey, "Unavailable")
        st.markdown(f"### {stmt_titles[skey]}  ·  `Source: {src}`")
        df_raw = stmt_bundle.raw_tables.get(skey)
        if df_raw is not None and not df_raw.empty:
            st.dataframe(df_raw, use_container_width=True, hide_index=True)
            st.download_button(
                label=f"Download {stmt_titles[skey]} (CSV)",
                data=df_raw.to_csv(index=False).encode("utf-8"),
                file_name=f"{stmt_bundle.resolved.base}_{skey}_{active_freq}.csv",
                mime="text/csv",
                key=f"dl_{skey}",
            )
        else:
            st.warning(f"{stmt_titles[skey]} unavailable from the configured providers for {exchange_tag}.")

# === TAB 5: RATIOS & FORENSIC SCREEN ===
with tab_forensic:
    metrics = stmt_bundle.metrics
    if not metrics.empty:
        st.subheader(f"Historical Ratio & EFQRS/EFSD Driver Table ({stmt_bundle.unit_label})")
        display_cols = [
            c for c in [
                "Period", "Revenue", "Revenue growth %", "Operating income", "Operating income growth %",
                "Operating margin %", "Net income", "Net income growth %", "Net margin %",
                "Operating cash flow", "CFO growth %", "CFO / Net income", "Cumulative CFO / NI",
                "CFO / Revenue %", "Free cash flow", "FCF / Net income", "Revenue-CFO Divergence (pp)",
                "Total assets", "Asset growth %", "Total equity", "Reserves growth %",
                "Total debt", "Debt growth %", "Debt / Assets %", "Debt / Equity",
                "Interest coverage", "Current ratio", "ROE (ending equity) %", "ROA (ending assets) %", "ROCE %",
                "Incremental NI / Incremental Assets",
            ] if c in metrics.columns
        ]
        show_df = metrics[display_cols].copy()
        show_df["Period"] = pd.to_datetime(show_df["Period"]).dt.strftime("%Y-%m-%d")
        st.dataframe(show_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Calculated Metrics & Drivers (CSV)",
            data=show_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{stmt_bundle.resolved.base}_metrics_{active_freq}.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("Rule-Based Forensic & Research Alerts")
        if stmt_bundle.is_financial:
            st.info("Non-financial forensic red-flag thresholds are withheld for banking/NBFC/insurance issuers.")
        elif stmt_bundle.alerts:
            st.dataframe(pd.DataFrame(stmt_bundle.alerts), use_container_width=True, hide_index=True)

        st.subheader("Isolation Forest ML Anomaly Screen")
        st.caption(stmt_bundle.anomaly_note)
        if not stmt_bundle.anomalies.empty and "Anomaly" in stmt_bundle.anomalies.columns and not stmt_bundle.is_financial:
            anom_df = stmt_bundle.anomalies.copy()
            anom_df["Period"] = pd.to_datetime(anom_df["Period"]).dt.strftime("%Y-%m-%d")
            st.dataframe(anom_df, use_container_width=True, hide_index=True)
    else:
        st.info("Forensic screening requires at least one mapped financial statement.")

# === TAB 6: DIAGNOSTICS & LINEAGE ===
with tab_diag:
    st.subheader("Provider Attribution")
    attr_rows = [
        {"Component": "Market Quote", "Provider": quote_provider, "Symbol": active_quote.get("provider_symbol", exchange_tag) if active_quote else exchange_tag},
        {"Component": "Price History (1Y)", "Provider": "Yahoo Finance" if not quote_bundle.price_history.empty else "Unavailable", "Symbol": ", ".join(stmt_bundle.resolved.yahoo_candidates)},
    ]
    for skey, src in stmt_bundle.sources.items():
        attr_rows.append({"Component": f"Statement: {skey}", "Provider": src, "Symbol": stmt_bundle.resolved.base})
    st.dataframe(pd.DataFrame(attr_rows), use_container_width=True, hide_index=True)

    all_errors = {**quote_bundle.errors, **stmt_bundle.errors}
    if all_errors:
        st.subheader("Provider Diagnostics & Fallback Log")
        for prov, msg in all_errors.items():
            st.warning(f"**{prov}:** {msg}")
    else:
        st.success("Primary providers succeeded with zero fallback errors.")

    with st.expander("Architecture, model roadmap & disclaimer"):
        st.markdown(
            """
            - **Analytical Architecture:** Raw Statements & Market Prices → Normalization → Conventional Ratios & Growth Series → Historical Trends & Volatility → **EFQRS (Quality & Resilience)** + **EFSD (Cross-Statement Divergence)** → Research Report & Deterioration Event Monitor.
            - **Phase 2 Roadmap (Supervised Deterioration Model):** Genuine out-of-sample financial deterioration probabilities require a multi-company, point-in-time historical panel dataset with sector labels and verified forward outcomes ($Y_{t+1}$). EquityLens deliberately withholds ML probability outputs until trained and calibrated, reporting transparent rule-based deterioration triggers today.
            - **Disclaimer:** EFQRS, EFSD, forensic alerts, and Isolation Forest flags are research-triage signals—not credit ratings, findings of fraud, or investment recommendations. Verify material figures against official exchange filings.
            """
        )

