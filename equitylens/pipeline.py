"""Unified data orchestration pipeline for EquityLens (Indian NSE/BSE & Global equities)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import pandas as pd

from equitylens.analysis import (
    build_research_analysis,
    calculate_metrics,
    canonicalize,
    equitylens_resilience_signal,
    is_financial_sector,
    ml_anomaly_screen,
    research_alerts,
)
from equitylens.fincrux import (
    FincruxClient,
    extract_fincrux_quote,
    normalize_fincrux_payload,
)
from equitylens.finnhub import FinnhubClient, normalize_finnhub_financials
from equitylens.fmp import FMPClient, normalize_fmp_records
from equitylens.market import finnhub_quote as parse_finnhub_quote
from equitylens.market import yahoo_quote_with_fallback
from equitylens.prowess_local import load_local_company
from equitylens.screener import ScreenerClient
from equitylens.symbols import ResolvedSymbol, parse_symbol
from equitylens.yahoo import fetch_yahoo_statements


@dataclass
class QuoteBundle:
    quote: dict[str, Any] | None = None
    provider: str = "Unavailable"
    price_history: pd.DataFrame = field(default_factory=pd.DataFrame)
    company_name: str = ""
    errors: dict[str, str] = field(default_factory=dict)


@dataclass
class StatementBundle:
    resolved: ResolvedSymbol
    company_name: str
    basis: str
    frequency: str
    unit_label: str
    sector_text: str = ""
    is_financial: bool = False
    top_ratios: dict[str, str] = field(default_factory=dict)
    fallback_quote: dict[str, Any] | None = None
    raw_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    normalized: dict[str, pd.DataFrame] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    canonical: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    alerts: list[dict[str, str]] = field(default_factory=list)
    signal: dict[str, Any] = field(default_factory=dict)
    analysis: dict[str, Any] = field(default_factory=dict)
    anomalies: pd.DataFrame = field(default_factory=pd.DataFrame)
    anomaly_note: str = ""


def fetch_market_quote_bundle(
    query: str,
    market: str = "india",
    keys: dict[str, str] | None = None,
    range_str: str = "1y",
) -> QuoteBundle:
    """Fetch live/delayed market quote and 1Y price history using market-appropriate routing.

    India (NSE/BSE): Yahoo Finance (.NS -> .BO) -> FMP (.NS/.BO) -> Finnhub (.NS/.BO)
    US / Global:     Finnhub -> FMP -> Yahoo Finance (Yahoo chart always attempted for price history)
    """
    keys = keys or {}
    resolved = parse_symbol(query, market=market)
    bundle = QuoteBundle()

    # Always attempt Yahoo Finance for OHLCV price history (and as primary quote for India).
    try:
        y_quote, y_chart = yahoo_quote_with_fallback(resolved.yahoo_candidates, range_str=range_str)
        bundle.price_history = y_chart
        if y_quote.get("company_name"):
            bundle.company_name = str(y_quote["company_name"])
        if resolved.market == "india":
            bundle.quote = y_quote
            bundle.provider = "Yahoo Finance"
            return bundle
    except Exception as exc:
        bundle.errors["Yahoo Finance (quote/chart)"] = str(exc)
        y_quote = None

    # For global stocks (or Indian fallback if Yahoo fails), try Finnhub and FMP.
    fh_key = str(keys.get("FINNHUB_API_KEY") or "").strip()
    fmp_key = str(keys.get("FMP_API_KEY") or "").strip()

    if resolved.market == "global":
        if fh_key:
            try:
                raw_q = FinnhubClient(fh_key).quote(resolved.finnhub_symbol)
                bundle.quote = parse_finnhub_quote(raw_q, symbol=resolved.finnhub_symbol, currency="USD")
                bundle.provider = "Finnhub"
                return bundle
            except Exception as exc:
                bundle.errors["Finnhub (quote)"] = str(exc)
        if fmp_key:
            try:
                bundle.quote = FMPClient(fmp_key).quote(resolved.fmp_symbol)
                bundle.provider = "FMP"
                return bundle
            except Exception as exc:
                bundle.errors["FMP (quote)"] = str(exc)
        if y_quote:
            bundle.quote = y_quote
            bundle.provider = "Yahoo Finance"
            return bundle
    else:
        if fmp_key:
            try:
                bundle.quote = FMPClient(fmp_key).quote(resolved.fmp_symbol)
                bundle.provider = "FMP"
                return bundle
            except Exception as exc:
                bundle.errors["FMP (quote)"] = str(exc)
        if fh_key:
            try:
                raw_q = FinnhubClient(fh_key).quote(resolved.finnhub_symbol)
                bundle.quote = parse_finnhub_quote(raw_q, symbol=resolved.finnhub_symbol, currency="INR")
                bundle.provider = "Finnhub"
                return bundle
            except Exception as exc:
                bundle.errors["Finnhub (quote)"] = str(exc)

    return bundle


def _needed_statements(frequency: str) -> tuple[str, ...]:
    return ("income",) if str(frequency).strip().lower() == "quarterly" else ("income", "balance", "cashflow")


def fetch_statements_and_analyze(
    query: str,
    market: str = "india",
    frequency: str = "annual",
    basis: str = "consolidated",
    limit: int = 5,
    keys: dict[str, str] | None = None,
    local_prowess_db: Path | None = None,
) -> StatementBundle:
    """Fetch statements across free-first provider chains and run EquityLens analytics.

    India (NSE/BSE) order: Screener.in -> Fincrux -> Yahoo Finance -> FMP -> Finnhub -> Local Prowess
    US / Global order:     FMP -> Yahoo Finance -> Finnhub
    """
    keys = keys or {}
    resolved = parse_symbol(query, market=market)
    freq = "quarterly" if str(frequency).strip().lower() == "quarterly" else "annual"
    req_basis = "standalone" if str(basis).strip().lower() == "standalone" else "consolidated"
    needed = _needed_statements(freq)

    unit_label = "₹ crore" if resolved.market == "india" else "USD million"
    bundle = StatementBundle(
        resolved=resolved,
        company_name=resolved.base,
        basis=req_basis,
        frequency=freq,
        unit_label=unit_label,
    )

    fincrux_key = str(keys.get("FINCRUX_API_KEY") or "").strip()
    fmp_key = str(keys.get("FMP_API_KEY") or "").strip()
    finnhub_key = str(keys.get("FINNHUB_API_KEY") or "").strip()

    def missing() -> list[str]:
        return [s for s in needed if s not in bundle.normalized]

    # ------------------------------------------------------------------
    # INDIA CHAIN: Screener.in -> Fincrux -> Yahoo -> FMP -> Finnhub -> Local Prowess
    # ------------------------------------------------------------------
    if resolved.market == "india":
        # 1. Screener.in (free, ~10Y Indian Ind AS statements in ₹ Crore + valuation ratios)
        try:
            scr = ScreenerClient().fetch_company(
                resolved.screener_symbol, frequency=freq, basis=req_basis, limit=limit
            )
            if scr.company_name:
                bundle.company_name = scr.company_name
            bundle.basis = scr.basis
            bundle.top_ratios.update(scr.top_ratios)
            if scr.sector_text:
                bundle.sector_text = scr.sector_text
            if scr.price is not None:
                bundle.fallback_quote = {
                    "price": scr.price,
                    "previous_close": None,
                    "change": None,
                    "change_pct": None,
                    "high": None,
                    "low": None,
                    "currency": "INR",
                    "status": "Screener page snapshot",
                    "timestamp": "Screener.in",
                    "provider": "Screener.in",
                    "provider_symbol": scr.symbol,
                }
            for key in ("income", "balance", "cashflow", "ratios"):
                if key in scr.normalized and key not in bundle.normalized:
                    bundle.normalized[key] = scr.normalized[key]
                    bundle.raw_tables[key] = scr.raw_tables[key]
                    bundle.sources[key] = f"Screener.in ({scr.basis})"
        except Exception as exc:
            bundle.errors["Screener.in"] = str(exc)

        # 2. Fincrux (only invoke if statements are still missing — preserves 5 calls/day Hobby quota!)
        if missing() and fincrux_key:
            try:
                fc = FincruxClient(fincrux_key)
                payload, fc_sym, actual_basis = fc.company_financials_with_fallback(
                    resolved.fincrux_symbol, statement_type=req_basis
                )
                fc_quote, fc_ratios = extract_fincrux_quote(payload, symbol=fc_sym)
                if fc_ratios:
                    for k, v in fc_ratios.items():
                        bundle.top_ratios.setdefault(k, v)
                if fc_quote and bundle.fallback_quote is None:
                    bundle.fallback_quote = fc_quote

                norm_map, raw_map = normalize_fincrux_payload(payload, freq)
                aliases = {
                    "income": ("Profit and loss", "Quarterly results"),
                    "balance": ("Balance sheet",),
                    "cashflow": ("Cash flow",),
                    "ratios": ("Financial ratios",),
                }
                for stmt_key, names in aliases.items():
                    if stmt_key in bundle.normalized:
                        continue
                    for n in names:
                        if n in norm_map and not norm_map[n].empty:
                            bundle.normalized[stmt_key] = norm_map[n]
                            bundle.raw_tables[stmt_key] = raw_map.get(n, norm_map[n])
                            bundle.sources[stmt_key] = f"Fincrux ({actual_basis})"
                            break
            except Exception as exc:
                bundle.errors["Fincrux"] = str(exc)

        # 3. Yahoo Finance (yfinance) — free fallback for NSE/BSE (.NS / .BO), scaled to ₹ Crore
        if missing():
            try:
                yf_res = fetch_yahoo_statements(
                    resolved.yahoo_candidates, frequency=freq, limit=limit, default_currency="INR"
                )
                if bundle.company_name == resolved.base and yf_res.get("company_name"):
                    bundle.company_name = yf_res["company_name"]
                if not bundle.sector_text and yf_res.get("sector_text"):
                    bundle.sector_text = yf_res["sector_text"]
                for stmt_key in missing():
                    if stmt_key in yf_res["normalized"]:
                        bundle.normalized[stmt_key] = yf_res["normalized"][stmt_key]
                        bundle.raw_tables[stmt_key] = yf_res["raw_tables"][stmt_key]
                        bundle.sources[stmt_key] = f"Yahoo Finance ({yf_res['symbol']})"
            except Exception as exc:
                bundle.errors["Yahoo Finance (statements)"] = str(exc)

        # 4. FMP (optional paid/supported fallback with .NS/.BO preserved)
        if missing() and fmp_key:
            fmp_client = FMPClient(fmp_key)
            for stmt_key in missing():
                try:
                    recs = fmp_client.statement(resolved.fmp_symbol, stmt_key, frequency=freq, limit=limit)
                    if recs:
                        norm = normalize_fmp_records(recs, stmt_key, target_currency="INR")
                        if not norm.empty:
                            bundle.normalized[stmt_key] = norm
                            bundle.raw_tables[stmt_key] = pd.DataFrame(recs)
                            bundle.sources[stmt_key] = f"FMP ({resolved.fmp_symbol})"
                except Exception as exc:
                    bundle.errors[f"FMP ({stmt_key})"] = str(exc)

        # 5. Finnhub (optional Enterprise/paid fallback with .NS/.BO)
        if missing() and finnhub_key:
            fh_client = FinnhubClient(finnhub_key)
            code_map = {"income": "ic", "balance": "bs", "cashflow": "cf"}
            for stmt_key in missing():
                try:
                    payload = fh_client.financials(resolved.finnhub_symbol, code_map[stmt_key], freq)
                    disp, norm = normalize_finnhub_financials(payload, stmt_key)
                    if not norm.empty:
                        bundle.normalized[stmt_key] = norm
                        bundle.raw_tables[stmt_key] = disp
                        bundle.sources[stmt_key] = f"Finnhub ({resolved.finnhub_symbol})"
                except Exception as exc:
                    bundle.errors[f"Finnhub ({stmt_key})"] = str(exc)

        # 6. Optional private local Prowess SQLite fallback
        if missing() and local_prowess_db is not None and local_prowess_db.exists():
            try:
                p_name, p_df = load_local_company(resolved.base, local_prowess_db)
                if p_name and not p_df.empty:
                    sub = p_df[p_df["Frequency"].astype(str).str.lower() == freq].copy()
                    if not sub.empty:
                        sub = sub.rename(columns={"Label": "Line item"})
                        sub["Statement"] = "CMIE Prowess (local)"
                        if bundle.company_name == resolved.base:
                            bundle.company_name = p_name
                        for stmt_key in missing():
                            bundle.normalized[stmt_key] = sub[["Period", "Statement", "Line item", "Value", "Unit"]]
                            bundle.raw_tables[stmt_key] = sub
                            bundle.sources[stmt_key] = "CMIE Prowess (local SQLite)"
            except Exception as exc:
                bundle.errors["CMIE Prowess (local)"] = str(exc)

    # ------------------------------------------------------------------
    # GLOBAL / US CHAIN: FMP -> Yahoo Finance -> Finnhub
    # ------------------------------------------------------------------
    else:
        if fmp_key:
            fmp_client = FMPClient(fmp_key)
            for stmt_key in missing():
                try:
                    recs = fmp_client.statement(resolved.fmp_symbol, stmt_key, frequency=freq, limit=limit)
                    if recs:
                        norm = normalize_fmp_records(recs, stmt_key, target_currency="USD")
                        if not norm.empty:
                            bundle.normalized[stmt_key] = norm
                            bundle.raw_tables[stmt_key] = pd.DataFrame(recs)
                            bundle.sources[stmt_key] = f"FMP ({resolved.fmp_symbol})"
                except Exception as exc:
                    bundle.errors[f"FMP ({stmt_key})"] = str(exc)

        if missing():
            try:
                yf_res = fetch_yahoo_statements(
                    resolved.yahoo_candidates, frequency=freq, limit=limit, default_currency="USD"
                )
                if bundle.company_name == resolved.base and yf_res.get("company_name"):
                    bundle.company_name = yf_res["company_name"]
                if not bundle.sector_text and yf_res.get("sector_text"):
                    bundle.sector_text = yf_res["sector_text"]
                if yf_res.get("unit_label"):
                    bundle.unit_label = yf_res["unit_label"]
                for stmt_key in missing():
                    if stmt_key in yf_res["normalized"]:
                        bundle.normalized[stmt_key] = yf_res["normalized"][stmt_key]
                        bundle.raw_tables[stmt_key] = yf_res["raw_tables"][stmt_key]
                        bundle.sources[stmt_key] = f"Yahoo Finance ({yf_res['symbol']})"
            except Exception as exc:
                bundle.errors["Yahoo Finance (statements)"] = str(exc)

        if missing() and finnhub_key:
            fh_client = FinnhubClient(finnhub_key)
            code_map = {"income": "ic", "balance": "bs", "cashflow": "cf"}
            for stmt_key in missing():
                try:
                    payload = fh_client.financials(resolved.finnhub_symbol, code_map[stmt_key], freq)
                    disp, norm = normalize_finnhub_financials(payload, stmt_key)
                    if not norm.empty:
                        bundle.normalized[stmt_key] = norm
                        bundle.raw_tables[stmt_key] = disp
                        bundle.sources[stmt_key] = f"Finnhub ({resolved.finnhub_symbol})"
                except Exception as exc:
                    bundle.errors[f"Finnhub ({stmt_key})"] = str(exc)

    # Mark unavailable statements cleanly.
    for s in needed:
        bundle.sources.setdefault(s, "Unavailable")

    # Detect financial/banking issuers so the dashboard can show the appropriate model caveat.
    bundle.is_financial = is_financial_sector(
        company_name=bundle.company_name,
        sector_text=bundle.sector_text,
        raw_frames=bundle.raw_tables,
    )

    # Canonicalize & compute analytics across all retrieved statements (supports single or mixed providers!).
    if bundle.normalized:
        bundle.canonical = canonicalize(bundle.normalized)
        if not bundle.canonical.empty:
            bundle.metrics = calculate_metrics(bundle.canonical, frequency=freq)
            bundle.alerts = research_alerts(bundle.metrics)
            bundle.signal = equitylens_resilience_signal(bundle.metrics)
            unique_sources = sorted({v for v in bundle.sources.values() if v != "Unavailable"})
            src_text = ", ".join(unique_sources) if unique_sources else "configured providers"
            bundle.analysis = build_research_analysis(
                bundle.metrics,
                company_name=bundle.company_name,
                frequency=freq,
                unit_label=bundle.unit_label,
                source_label=src_text,
            )
            bundle.anomalies, bundle.anomaly_note = ml_anomaly_screen(bundle.metrics)

    return bundle
