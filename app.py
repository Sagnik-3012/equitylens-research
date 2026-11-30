"""EquityLens — Streamlit Equity Research Dashboard for Indian (NSE/BSE) & Global Equities."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from equitylens.pipeline import fetch_market_quote_bundle, fetch_statements_and_analyze

st.set_page_config(
    page_title="EquityLens | Equity Research Dashboard",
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


# ------------------------------------------------------------------
# SIDEBAR CONTROLS
# ------------------------------------------------------------------
with st.sidebar:
    st.title("📈 EquityLens")
    st.caption("Analyst first-pass screening & financial due diligence")

    with st.form("lookup_form"):
        market_label = st.selectbox(
            "Market universe",
            ["India (NSE/BSE)", "US / Global"],
            index=0,
            help="Prevents ticker collisions like TCS (Tata Consultancy Services vs The Container Store).",
        )
        market_code = "india" if market_label.startswith("India") else "global"
        placeholder = "INFY, TCS, RELIANCE, HDFCBANK, 500209" if market_code == "india" else "AAPL, MSFT, NVDA"
        query_input = st.text_input("Ticker, company name, or BSE code", value=st.session_state.get("eq_query", ""), placeholder=placeholder)
        frequency_label = st.radio("Reporting frequency", ["Annual", "Quarterly"], horizontal=True)
        basis_label = st.radio(
            "Accounting basis (India)",
            ["Consolidated", "Standalone"],
            horizontal=True,
            help="Falls back automatically if a company reports only standalone or consolidated statements.",
        )
        limit_val = st.slider("Periods to display", 3, 12, 6)
        submitted = st.form_submit_button("Analyse Company", type="primary", use_container_width=True)

    if st.button("Refresh data (clear cache)", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("**Data provider status**")
    st.caption("🟢 Screener.in (India statements · no key)")
    st.caption("🟢 Yahoo Finance (Quotes, charts & backup statements · no key)")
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
    st.title("EquityLens Research Dashboard")
    st.markdown(
        "Enter an Indian NSE/BSE symbol (e.g., **INFY**, **TCS**, **RELIANCE**, **ITC**, **TATAMOTORS**, or a 6-digit BSE code like **500209**) "
        "or switch to **US / Global** in the sidebar to analyse global equities."
    )
    quick_cols = st.columns(4)
    for col, sample in zip(quick_cols, ["INFY", "TCS", "RELIANCE", "ITC"]):
        if col.button(f"Try {sample} (NSE)", use_container_width=True):
            st.session_state["eq_query"] = sample
            st.session_state["eq_market"] = "india"
            st.session_state["eq_frequency"] = "annual"
            st.session_state["eq_basis"] = "consolidated"
            st.session_state["eq_limit"] = 6
            st.rerun()
    st.stop()

active_query = st.session_state["eq_query"]
active_market = st.session_state.get("eq_market", "india")
active_freq = st.session_state.get("eq_frequency", "annual")
active_basis = st.session_state.get("eq_basis", "consolidated")
active_limit = int(st.session_state.get("eq_limit", 6))
keys_tuple = tuple(sorted(API_KEYS.items()))

with st.spinner(f"Fetching market data and financial statements for {active_query}..."):
    quote_bundle = cached_market_quote(active_query, active_market, keys_tuple)
    stmt_bundle = cached_financial_bundle(
        active_query, active_market, active_freq, active_basis, active_limit, keys_tuple
    )

# Resolve best display name and quote (Yahoo/Finnhub/FMP first, then Screener/Fincrux snapshot).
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
# COMPANY HEADER & MARKET SNAPSHOT
# ------------------------------------------------------------------
exchange_tag = f"{stmt_bundle.resolved.base}.{stmt_bundle.resolved.exchange}" if stmt_bundle.resolved.exchange else stmt_bundle.resolved.base
st.title(f"{company_title}")
meta_parts = [f"Ticker: **{exchange_tag}**", f"Frequency: **{active_freq.title()}**"]
if stmt_bundle.resolved.market == "india":
    meta_parts.append(f"Basis: **{stmt_bundle.basis.title()}**")
meta_parts.append(f"Statement Unit: **{stmt_bundle.unit_label}**")
if stmt_bundle.sector_text:
    meta_parts.append(f"Sector: **{stmt_bundle.sector_text}**")
st.caption(" · ".join(meta_parts))

if stmt_bundle.is_financial:
    st.warning(
        "**Financial Sector Issuer Detected (Bank / NBFC / Insurance):** Standard non-financial leverage "
        "(Debt/Assets), cash-conversion (CFO/Net Income), and EFRIS thresholds are withheld from automated "
        "scoring because financial institutions require a separate banking/NBFC analytical model (NIM, GNPA, CAR)."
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

# Valuation highlights strip from Screener / Fincrux top ratios.
if stmt_bundle.top_ratios:
    preferred_keys = ["Market Cap", "Stock P/E", "Book Value", "ROCE", "ROE", "High / Low", "Dividend Yield"]
    shown = [(k, stmt_bundle.top_ratios[k]) for k in preferred_keys if k in stmt_bundle.top_ratios]
    if shown:
        v_cols = st.columns(min(len(shown), 6))
        for col, (k, v) in zip(v_cols, shown[:6]):
            col.metric(k, v)

# ------------------------------------------------------------------
# TABBED ANALYST WORKSPACE
# ------------------------------------------------------------------
tab_overview, tab_statements, tab_forensic, tab_diag = st.tabs(
    ["📊 Overview & Assessment", "📑 Financial Statements", "🔍 Trends & Forensic Screen", "⚙️ Diagnostics & Lineage"]
)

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
        st.subheader("Fundamental Snapshot")
        latest = metrics.iloc[-1]
        k_cols = st.columns(5)
        k_cols[0].metric("Latest Revenue", _format_metric_value(latest.get("Revenue"), "num", stmt_bundle.unit_label))
        k_cols[1].metric("Latest Net Income", _format_metric_value(latest.get("Net income"), "num", stmt_bundle.unit_label))
        k_cols[2].metric("Net Margin", _format_metric_value(latest.get("Net margin %"), "pct"))
        k_cols[3].metric("CFO / Net Income", "N/A (Fin.)" if stmt_bundle.is_financial else _format_metric_value(latest.get("CFO / Net income"), "ratio"))
        score_val = None if stmt_bundle.is_financial else stmt_bundle.signal.get("score")
        k_cols[4].metric("EFRIS Signal", f"{score_val:.1f} / 100" if score_val is not None else "Withheld" if stmt_bundle.is_financial else "—")

        # Visual Financial Trends (Revenue, Net Profit & Operating Margin)
        chart_df = metrics.dropna(subset=["Period"]).copy()
        chart_df["Label"] = pd.to_datetime(chart_df["Period"]).dt.strftime("%b %Y")
        if chart_df["Revenue"].notna().any() or chart_df["Net income"].notna().any():
            st.subheader("Revenue, Net Profit & Margin Trend")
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

        # Analyst Assessment
        analysis = stmt_bundle.analysis
        if analysis:
            st.subheader("Analyst Assessment")
            st.markdown(f"**{analysis.get('headline', '')}** — *{analysis.get('stance', '')}*")
            st.write(analysis.get("summary", ""))
            col_pos, col_con = st.columns(2)
            with col_pos:
                st.markdown("**Positive signals**")
                for item in analysis.get("positives", []):
                    st.write(f"• {item}")
            with col_con:
                st.markdown("**Concerns & limitations**")
                for item in analysis.get("concerns", []):
                    st.write(f"• {item}")
            if analysis.get("recommendations"):
                st.markdown("**Recommended analyst follow-up**")
                for item in analysis["recommendations"]:
                    st.write(f"• {item}")
            with st.expander("EFRIS signal methodology"):
                st.write(stmt_bundle.signal.get("note", ""))
                if stmt_bundle.signal.get("components") and not stmt_bundle.is_financial:
                    st.json(stmt_bundle.signal["components"])
    else:
        st.info("No canonical financial metrics could be computed for this ticker. Check the Financial Statements and Diagnostics tabs.")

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
            csv_bytes = df_raw.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download {stmt_titles[skey]} (CSV)",
                data=csv_bytes,
                file_name=f"{stmt_bundle.resolved.base}_{skey}_{active_freq}.csv",
                mime="text/csv",
                key=f"dl_{skey}",
            )
        else:
            st.warning(f"{stmt_titles[skey]} unavailable from the configured providers for {exchange_tag}.")

with tab_forensic:
    metrics = stmt_bundle.metrics
    if not metrics.empty:
        st.subheader(f"Historical Ratio & Financial Trend Table ({stmt_bundle.unit_label})")
        display_cols = [
            c for c in [
                "Period", "Revenue", "Revenue growth %", "Operating income", "Operating margin %",
                "Net income", "Net income growth %", "Net margin %", "Total assets", "Total equity",
                "Total debt", "Operating cash flow", "Free cash flow", "CFO / Net income",
                "Debt / Assets %", "Debt / Equity", "Interest coverage", "Current ratio",
                "ROE (ending equity) %", "ROA (ending assets) %",
            ] if c in metrics.columns
        ]
        show_df = metrics[display_cols].copy()
        show_df["Period"] = pd.to_datetime(show_df["Period"]).dt.strftime("%Y-%m-%d")
        st.dataframe(show_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Calculated Metrics (CSV)",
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

    with st.expander("Free-tier coverage notes & disclaimer"):
        st.markdown(
            """
            - **Indian Equities (NSE/BSE):** Quotes and 1Y charts come from **Yahoo Finance** (`.NS` / `.BO`, no API key required).
              Statements come primarily from **Screener.in** (public Ind AS tables in ₹ Crore, no API key required), with automatic
              fallbacks to **Fincrux** (cached 24h to preserve the 5 calls/day Hobby limit), **Yahoo Finance (`yfinance`)**, **FMP**, and **Finnhub**.
            - **US / Global Equities:** Quotes come from **Finnhub → FMP → Yahoo Finance**; statements come from **FMP → Yahoo Finance → Finnhub**.
            - **Free-Tier API Constraints:** FMP Basic and Finnhub Free plans primarily cover US tickers and restrict Indian NSE/BSE
              fundamental statements (returning HTTP 402/403). EquityLens handles those responses gracefully without crashing.
            - **Research Disclaimer:** Forensic alerts, Isolation Forest anomalies, and the EFRIS prototype score are first-pass
              research triage signals—not findings of fraud, credit ratings, or investment advice. Verify material figures against official filings.
            """
        )
