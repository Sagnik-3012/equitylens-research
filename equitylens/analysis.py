"""Equity research analytics for Indian & global financial statement data.

Calculations are deliberately transparent. Missing inputs are never silently
turned into zeros, while standard accounting identities (e.g. Revenue - Expenses,
Equity Capital + Reserves, Debtor Days -> implied Receivables) and annual/interim
period alignment ensure every computable ratio is derived from available data.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

ALIASES: dict[str, list[str]] = {
    "Revenue": [
        "sales", "revenue", "total revenue", "operating revenue", "net sales",
        "sales revenue", "total net sales", "revenue from operations", "sales from operations",
    ],
    "Total expenses": ["expenses", "total expenses", "total expenditure", "operating expense", "cost and expenses"],
    "Operating income": ["operating profit", "operating income", "income from operations", "ebit", "financing profit"],
    "Operating margin %": ["opm %", "opm", "operating margin %", "operating profit margin", "financing margin %"],
    "Other income": ["other income"],
    "Finance costs": ["interest", "interest expense", "finance cost", "finance costs"],
    "Depreciation": ["depreciation", "depreciation and amortisation", "depreciation and amortization", "reconciled depreciation"],
    "Profit before tax": ["profit before tax", "pbt", "profit before taxation", "pretax income", "income before tax"],
    "Tax rate %": ["tax %", "tax rate %", "effective tax rate", "tax percentage"],
    "Income tax expense": ["income tax expense", "tax provision", "tax"],
    "Net income": [
        "net profit", "net income", "profit after tax", "profit loss after tax",
        "reported profit after tax", "profit for the year", "profit for the period",
    ],
    "EPS": ["eps", "eps in rs", "earnings per share", "basic earnings per share", "basic eps", "diluted eps"],
    "Total assets": ["total assets", "total liabilities"],
    "Equity capital": ["equity capital", "share capital", "paid up equity capital"],
    "Reserves": ["reserves", "reserves and surplus", "other equity", "retained earnings"],
    "Total equity": [
        "total equity", "total shareholders equity", "total stockholders equity",
        "stockholders equity", "common stock equity", "shareholders funds",
    ],
    "Borrowings": ["borrowings", "total borrowings", "total debt", "debt"],
    "Long-term debt": ["long term debt", "long term borrowings", "noncurrent debt"],
    "Short-term debt": ["short term debt", "short term borrowings", "current debt"],
    "Current assets": ["total current assets", "current assets"],
    "Current liabilities": ["total current liabilities", "current liabilities"],
    "Cash": ["cash and cash equivalents", "cash equivalents", "cash and bank balances", "cash"],
    "Receivables": ["trade receivables", "accounts receivable", "receivables", "sundry debtors"],
    "Inventory": ["inventories", "inventory", "stocks"],
    "Trade payables": ["trade payables", "accounts payable", "sundry creditors"],
    "Fixed assets": ["fixed assets", "property plant and equipment", "net block", "net ppe"],
    "Operating cash flow": [
        "cash from operating activity", "cash from operating activities",
        "net cash from operating activities", "net cash flow from operating activities",
        "net cash provided by operating activities", "operating cash flow",
        "cash flow from operations",
    ],
    "Investing cash flow": [
        "cash from investing activity", "cash from investing activities",
        "net cash from investing activities", "investing cash flow",
    ],
    "Financing cash flow": [
        "cash from financing activity", "cash from financing activities",
        "net cash from financing activities", "financing cash flow",
    ],
    "Net cash flow": ["net cash flow", "net change in cash", "net increase decrease in cash", "changes in cash"],
    "Free cash flow": ["free cash flow", "fcf"],
    "Capital expenditure": [
        "capital expenditure", "capital expenditures", "capex",
        "purchase of fixed assets", "purchase of property plant and equipment",
    ],
    # Reported ratio table items (e.g. Screener.in / Fincrux #ratios section)
    "Debtor days": ["debtor days", "receivable days", "days sales outstanding"],
    "Inventory days": ["inventory days", "days inventory"],
    "Days payable": ["days payable", "payable days"],
    "ROCE %": ["roce %", "roce", "return on capital employed"],
}

_FINANCIAL_SECTOR_KEYWORDS = (
    "bank", "banking", "nbfc", "finance", "financial services", "insurance",
    "housing finance", "microfinance", "broking", "asset management", "life insurance",
)
_FINANCIAL_LINE_ITEMS = {"financing profit", "financing margin", "deposits", "gross npa", "net npa", "casa"}


def clean_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^.*?us-gaap[_:]", "", text)
    text = re.sub(r"\s*[+\-]\s*$", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def is_financial_sector(
    company_name: str = "",
    sector_text: str = "",
    raw_frames: dict[str, pd.DataFrame] | None = None,
) -> bool:
    """Detect banks, NBFCs, and insurers where standard non-financial leverage/CFO models do not apply."""
    combined = f"{company_name} {sector_text}".lower()
    if any(kw in combined for kw in _FINANCIAL_SECTOR_KEYWORDS):
        return True
    if raw_frames:
        for df in raw_frames.values():
            if df is None or df.empty:
                continue
            first_col = df.iloc[:, 0].astype(str).map(clean_label)
            if any(any(marker in lbl for marker in _FINANCIAL_LINE_ITEMS) for lbl in first_col):
                return True
    return False


def normalize_statement(payload: dict, statement: str, frequency: str) -> pd.DataFrame:
    """Backward-compatible normaliser for Finnhub/XBRL series test fixtures."""
    rows: list[dict[str, Any]] = []
    series = payload.get("series", {}) if isinstance(payload, dict) else {}
    periods = series.get(frequency, []) if isinstance(series, dict) else []
    if isinstance(periods, list):
        for period_obj in periods:
            if not isinstance(period_obj, dict):
                continue
            period = period_obj.get("period") or period_obj.get("endDate") or period_obj.get("date")
            items = period_obj.get("v") or period_obj.get("data") or []
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict):
                    continue
                label = item.get("label") or item.get("concept") or item.get("name") or item.get("metric") or "Unknown"
                try:
                    value = float(item.get("value", item.get("val")))
                except (TypeError, ValueError):
                    value = np.nan
                rows.append({"Period": period, "Statement": statement, "Line item": str(label),
                             "Value": value, "Unit": item.get("unit", "Provider unit"),
                             "Concept": item.get("concept", "")})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["Period"] = pd.to_datetime(frame["Period"], errors="coerce")
        frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce")
        frame = frame.dropna(subset=["Period", "Value"]).sort_values("Period")
    return frame


def _drop_interim_balance_sheet_rows(out: pd.DataFrame) -> pd.DataFrame:
    """Remove Balance-Sheet-only half-yearly interim columns (e.g. Sep 2026) from annual series.

    Indian providers (Screener.in, Fincrux) append the latest semi-annual Balance Sheet
    column (Sep) onto an otherwise annual (Mar) Balance Sheet table while P&L and Cash Flow
    end at Mar. Keeping that interim row as the tail of an annual DataFrame turns latest
    Revenue, Net Income, Operating Margin, and CFO into NaN and breaks annual YoY shifts.
    """
    if out.empty or len(out) < 2:
        return out
    flow_cols = [c for c in ("Revenue", "Operating income", "Net income", "Operating cash flow") if c in out.columns]
    if not flow_cols:
        return out
    has_flow = out[flow_cols].notna().any(axis=1)
    if int(has_flow.sum()) < 2:
        return out

    # Dominant fiscal year-end month among periods that report P&L / Cash Flow.
    flow_months = pd.to_datetime(out.loc[has_flow, "Period"]).dt.month
    fy_month = int(flow_months.mode().iloc[0])

    row_months = pd.to_datetime(out["Period"]).dt.month
    # Exclude rows that have NO flow items (P&L/CFO) AND sit in a non-fiscal-year-end month.
    is_interim_bs_only = (~has_flow) & (row_months != fy_month)
    if is_interim_bs_only.any():
        out = out.loc[~is_interim_bs_only].reset_index(drop=True)
    return out


def canonicalize(statements: dict[str, pd.DataFrame], frequency: str = "annual") -> pd.DataFrame:
    frames = [f for f in statements.values() if isinstance(f, pd.DataFrame) and not f.empty]
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    required = {"Period", "Line item", "Value"}
    if not required.issubset(raw.columns):
        return pd.DataFrame()
    raw["Period"] = pd.to_datetime(raw["Period"], errors="coerce")
    raw["Value"] = pd.to_numeric(raw["Value"], errors="coerce")
    raw = raw.dropna(subset=["Period", "Value"]).copy()
    if raw.empty:
        return pd.DataFrame()

    raw["_label"] = raw["Line item"].map(clean_label)
    alias_map = {k: [clean_label(x) for x in v] for k, v in ALIASES.items()}
    records: list[dict[str, Any]] = []

    for period, group in raw.groupby("Period", sort=True):
        record: dict[str, Any] = {"Period": period}
        for canonical, aliases in alias_map.items():
            exact = group[group["_label"].isin(aliases)]
            if exact.empty:
                matches = []
                for alias in sorted(aliases, key=len, reverse=True):
                    if len(alias) < 5:
                        continue
                    found = group[group["_label"].str.contains(re.escape(alias), regex=True)]
                    if not found.empty:
                        matches.append(found)
                candidates = pd.concat(matches).drop_duplicates() if matches else pd.DataFrame()
            else:
                candidates = exact
            if not candidates.empty:
                record[canonical] = float(candidates.iloc[0]["Value"])
        records.append(record)

    out = pd.DataFrame(records).sort_values("Period").reset_index(drop=True)

    # Align annual series to full fiscal years (removes Screener/Fincrux interim Sep BS column).
    if str(frequency or "annual").strip().lower() == "annual":
        out = _drop_interim_balance_sheet_rows(out)

    # Derive standard accounting identities wherever the direct line item was omitted.
    if "Total equity" not in out.columns:
        out["Total equity"] = np.nan
    cap = out.get("Equity capital", pd.Series(np.nan, index=out.index))
    reserves = out.get("Reserves", pd.Series(np.nan, index=out.index))
    derived_eq = (cap.fillna(0) + reserves.fillna(0)).where(cap.notna() | reserves.notna())
    out["Total equity"] = out["Total equity"].combine_first(derived_eq)

    if "Borrowings" in out:
        out["Total debt"] = out["Borrowings"]
    else:
        long_term = out.get("Long-term debt", pd.Series(np.nan, index=out.index))
        short_term = out.get("Short-term debt", pd.Series(np.nan, index=out.index))
        total = long_term.fillna(0) + short_term.fillna(0)
        out["Total debt"] = total.where(long_term.notna() | short_term.notna())

    # Derive Operating income from Revenue - Total expenses or Revenue * OPM% if missing.
    if "Operating income" not in out.columns:
        out["Operating income"] = np.nan
    if "Revenue" in out.columns and "Total expenses" in out.columns:
        out["Operating income"] = out["Operating income"].combine_first(out["Revenue"] - out["Total expenses"])
    if "Revenue" in out.columns and "Operating margin %" in out.columns:
        out["Operating income"] = out["Operating income"].combine_first(
            out["Revenue"] * (out["Operating margin %"] / 100.0)
        )

    # Derive implied Receivables from Debtor days & Revenue (Screener #ratios table) when BS lacks Trade Receivables.
    if "Receivables" not in out.columns:
        out["Receivables"] = np.nan
    if "Debtor days" in out.columns and "Revenue" in out.columns:
        implied_rec = np.where(
            out["Debtor days"].notna() & out["Revenue"].notna() & (out["Revenue"] > 0) & (out["Debtor days"] >= 0),
            out["Revenue"] * (out["Debtor days"] / 365.0),
            np.nan,
        )
        out["Receivables"] = out["Receivables"].combine_first(pd.Series(implied_rec, index=out.index))

    # Derive implied Inventory from Inventory days & Total expenses when BS lacks Inventories.
    if "Inventory" not in out.columns:
        out["Inventory"] = np.nan
    if "Inventory days" in out.columns and "Total expenses" in out.columns:
        implied_inv = np.where(
            out["Inventory days"].notna() & out["Total expenses"].notna() & (out["Total expenses"] > 0) & (out["Inventory days"] >= 0),
            out["Total expenses"] * (out["Inventory days"] / 365.0),
            np.nan,
        )
        out["Inventory"] = out["Inventory"].combine_first(pd.Series(implied_inv, index=out.index))

    return out


def _safe_growth(series: pd.Series, lag: int, allow_negative_base: bool = False) -> pd.Series:
    """Compute YoY growth (%) safely across non-null lags.

    When allow_negative_base=True, turnaround periods (prior < 0) use |prior| in the
    denominator so improvement from negative to positive is captured instead of NaN.
    """
    prev = series.shift(lag)
    if allow_negative_base:
        valid = prev.notna() & series.notna() & (prev.abs() > 1e-6)
        raw = np.where(valid, (series - prev) / prev.abs() * 100.0, np.nan)
        return pd.Series(np.clip(raw, -500.0, 500.0), index=series.index)
    return pd.Series(
        np.where((prev.notna()) & (series.notna()) & (prev > 0), (series - prev) / prev * 100.0, np.nan),
        index=series.index,
    )


def calculate_metrics(frame: pd.DataFrame, frequency: str = "annual") -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    out = frame.copy().sort_values("Period").reset_index(drop=True)
    fields = [
        "Revenue", "Total expenses", "Operating income", "Operating margin %", "Other income",
        "Finance costs", "Depreciation", "Profit before tax", "Net income", "Total assets",
        "Reserves", "Total equity", "Total debt", "Current assets", "Current liabilities", "Cash",
        "Receivables", "Inventory", "Trade payables", "Operating cash flow", "Investing cash flow",
        "Financing cash flow", "Net cash flow", "Free cash flow", "Capital expenditure",
        "Debtor days", "Inventory days", "ROCE %",
    ]
    for col in fields:
        if col not in out:
            out[col] = np.nan

    lag = 4 if frequency.lower() == "quarterly" else 1

    # Core YoY growth series
    out["Revenue growth %"] = out["Revenue"].pct_change(periods=lag, fill_method=None) * 100
    out["Operating income growth %"] = _safe_growth(out["Operating income"], lag, allow_negative_base=True)
    out["Net income growth %"] = _safe_growth(out["Net income"], lag, allow_negative_base=True)
    out["Expense growth %"] = out["Total expenses"].pct_change(periods=lag, fill_method=None) * 100
    out["CFO growth %"] = _safe_growth(out["Operating cash flow"], lag, allow_negative_base=True)
    out["Asset growth %"] = _safe_growth(out["Total assets"], lag)
    out["Reserves growth %"] = _safe_growth(out["Reserves"], lag, allow_negative_base=True)
    out["Debt growth %"] = _safe_growth(out["Total debt"], lag)

    # Profitability & margins
    out["Net margin %"] = np.where(out["Revenue"] != 0, out["Net income"] / out["Revenue"] * 100, np.nan)
    calculated_opm = np.where(out["Revenue"] != 0, out["Operating income"] / out["Revenue"] * 100, np.nan)
    out["Operating margin calculated %"] = calculated_opm
    out["Operating margin %"] = out["Operating margin %"].combine_first(out["Operating margin calculated %"])
    out["PBT margin %"] = np.where(out["Revenue"] != 0, out["Profit before tax"] / out["Revenue"] * 100, np.nan)

    # Coverage, leverage & liquidity
    out["Interest coverage"] = np.where(
        out["Finance costs"] > 0, out["Operating income"] / out["Finance costs"], np.nan
    )
    out["Debt / Assets %"] = np.where(
        out["Total assets"] > 0, out["Total debt"] / out["Total assets"] * 100, np.nan
    )
    out["Debt / Equity"] = np.where(
        out["Total equity"] > 0, out["Total debt"] / out["Total equity"], np.nan
    )
    out["Current ratio"] = np.where(
        out["Current liabilities"] > 0, out["Current assets"] / out["Current liabilities"], np.nan
    )
    out["Cash / Debt"] = np.where(
        out["Total debt"] > 0, out["Cash"] / out["Total debt"], np.nan
    )

    # Cash conversion & Free Cash Flow
    out["CFO / Net income"] = np.where(
        out["Net income"] != 0, out["Operating cash flow"] / out["Net income"], np.nan
    )
    out["CFO / Revenue %"] = np.where(
        out["Revenue"] != 0, out["Operating cash flow"] / out["Revenue"] * 100, np.nan
    )
    capex = out["Capital expenditure"].abs()
    derived_fcf = out["Operating cash flow"] - capex
    out["Free cash flow"] = out["Free cash flow"].combine_first(derived_fcf)
    out["FCF / Net income"] = np.where(
        out["Net income"] > 0, out["Free cash flow"] / out["Net income"], np.nan
    )

    # Multi-period cumulative Earnings-to-Cash Integrity (rolling 3-5 periods)
    window = 5 if frequency.lower() == "annual" else 8
    min_win = 2 if frequency.lower() == "annual" else 4
    roll_cfo = out["Operating cash flow"].rolling(window=window, min_periods=min_win).sum()
    roll_ni = out["Net income"].rolling(window=window, min_periods=min_win).sum()
    out["Cumulative CFO / NI"] = np.where(roll_ni > 0, roll_cfo / roll_ni, np.nan)

    # Returns & Capital Efficiency
    out["ROE (ending equity) %"] = np.where(
        out["Total equity"] > 0, out["Net income"] / out["Total equity"] * 100, np.nan
    )
    out["ROA (ending assets) %"] = np.where(
        out["Total assets"] > 0, out["Net income"] / out["Total assets"] * 100, np.nan
    )
    # Derive ROCE % if not directly reported (EBIT / (Total Equity + Total Debt))
    cap_employed = out["Total equity"].fillna(0) + out["Total debt"].fillna(0)
    derived_roce = np.where(
        (out["Total equity"].notna() | out["Total debt"].notna()) & (cap_employed > 0) & out["Operating income"].notna(),
        out["Operating income"] / cap_employed * 100.0,
        np.nan,
    )
    out["ROCE %"] = out["ROCE %"].combine_first(pd.Series(derived_roce, index=out.index))

    # Incremental earnings per incremental assets (CER_growth = dNI / dAssets) with strict denominator guardrail
    d_ni = out["Net income"] - out["Net income"].shift(lag)
    d_assets = out["Total assets"] - out["Total assets"].shift(lag)
    prev_assets = out["Total assets"].shift(lag)
    valid_cer_denom = (
        d_assets.notna()
        & prev_assets.notna()
        & (prev_assets > 0)
        & (d_assets > 0.02 * prev_assets)
    )
    out["Incremental NI / Incremental Assets"] = np.where(valid_cer_denom, d_ni / d_assets, np.nan)

    # Growth & working-capital divergence trackers
    out["Receivables growth %"] = _safe_growth(out["Receivables"], lag)
    out["Receivables minus revenue growth (pp)"] = out["Receivables growth %"] - out["Revenue growth %"]
    out["Revenue-CFO Divergence (pp)"] = np.where(
        out["Revenue growth %"].notna() & out["CFO growth %"].notna(),
        np.maximum(0.0, out["Revenue growth %"] - out["CFO growth %"]),
        np.nan,
    )

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


def _latest_valid_val(metrics: pd.DataFrame, col: str) -> float | None:
    if col not in metrics.columns:
        return None
    s = pd.to_numeric(metrics[col], errors="coerce").dropna()
    return None if s.empty else float(s.iloc[-1])


def research_alerts(metrics: pd.DataFrame) -> list[dict[str, str]]:
    if metrics.empty:
        return [{"Severity": "Data gap", "Signal": "No mapped financial history",
                 "Evidence": "No canonical statement values were extracted.",
                 "Follow-up": "Inspect provider tables and field mapping before interpreting the company."}]
    alerts: list[dict[str, str]] = []
    cfo_ni = _latest_valid_val(metrics, "CFO / Net income")
    if cfo_ni is not None and cfo_ni < 0.8:
        alerts.append({"Severity": "Review", "Signal": "Weak cash conversion",
                       "Evidence": f"CFO / net income is {cfo_ni:.2f}x.",
                       "Follow-up": "Reconcile profit to operating cash flow; inspect receivables, inventory and working-capital movements."})
    cum_cfo_ni = _latest_valid_val(metrics, "Cumulative CFO / NI")
    if cum_cfo_ni is not None and cum_cfo_ni < 0.75:
        alerts.append({"Severity": "Review", "Signal": "Persistently weak multi-year cash conversion",
                       "Evidence": f"Multi-period cumulative CFO / Net Income is {cum_cfo_ni:.2f}x.",
                       "Follow-up": "Assess whether recurring accruals or working-capital absorption are eroding cash earnings."})
    debt_assets = _latest_valid_val(metrics, "Debt / Assets %")
    if debt_assets is not None and debt_assets > 40:
        alerts.append({"Severity": "Review", "Signal": "Elevated balance-sheet leverage",
                       "Evidence": f"Debt / assets is {debt_assets:.1f}%.",
                       "Follow-up": "Review debt maturity, interest coverage, refinancing needs and cash availability."})
    rec_gap = _latest_valid_val(metrics, "Receivables minus revenue growth (pp)")
    if rec_gap is not None and rec_gap > 15:
        alerts.append({"Severity": "Review", "Signal": "Receivables outpacing revenue",
                       "Evidence": f"Receivables growth exceeds revenue growth by {rec_gap:.1f} percentage points.",
                       "Follow-up": "Review receivable ageing, collection trends, contract assets and revenue-recognition policies."})
    rev_cfo_div = _latest_valid_val(metrics, "Revenue-CFO Divergence (pp)")
    if rev_cfo_div is not None and rev_cfo_div > 20:
        alerts.append({"Severity": "Watch", "Signal": "Revenue growth outpacing CFO growth",
                       "Evidence": f"Revenue growth exceeds CFO growth by {rev_cfo_div:.1f} percentage points.",
                       "Follow-up": "Check whether topline expansion is funded by credit extension, inventory build, or margin dilution."})
    rg, ng = _latest_valid_val(metrics, "Revenue growth %"), _latest_valid_val(metrics, "Net income growth %")
    if rg is not None and ng is not None and ng < 0 < rg:
        alerts.append({"Severity": "Watch", "Signal": "Profit declining despite revenue growth",
                       "Evidence": f"Revenue growth is {rg:.1f}% while net-income growth is {ng:.1f}%.",
                       "Follow-up": "Investigate input costs, pricing/mix, finance costs, tax and exceptional items."})
    margin = _latest_valid_val(metrics, "Net margin %")
    if margin is not None and margin < 0:
        alerts.append({"Severity": "Review", "Signal": "Negative net margin",
                       "Evidence": f"Net margin is {margin:.1f}%.",
                       "Follow-up": "Assess whether losses are recurring, cash-funded and accompanied by impairment disclosures."})
    if not alerts:
        alerts.append({"Severity": "No trigger", "Signal": "No configured threshold crossed",
                       "Evidence": "No available latest-period metric crossed the current screening thresholds.",
                       "Follow-up": "Continue monitoring. No alert is not assurance of financial integrity."})
    return alerts


def _format_amount(value: float, unit_label: str) -> str:
    if "₹" in unit_label or "inr" in unit_label.lower():
        return f"₹{value:,.2f} crore"
    if "usd" in unit_label.lower():
        return f"${value:,.2f} million"
    return f"{value:,.2f} ({unit_label})"


def build_research_analysis(
    metrics: pd.DataFrame,
    company_name: str = "the company",
    frequency: str = "annual",
    unit_label: str = "₹ crore",
    source_label: str = "configured providers",
    efqrs: dict[str, Any] | None = None,
    efsd: dict[str, Any] | None = None,
    trajectories: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Create evidence-led analyst commentary integrating EFQRS, EFSD and trajectories."""
    if metrics.empty:
        return {
            "stance": "Insufficient data", "headline": "Financial analysis unavailable",
            "summary": "The provider response could not be mapped to the standard financial model.",
            "positives": [], "concerns": ["No usable financial periods were extracted."],
            "recommendations": ["Check the raw provider statement tables and mapping before drawing conclusions."],
        }
    date_text = pd.to_datetime(metrics["Period"].iloc[-1]).strftime("%d %b %Y")
    period_type = "quarter" if frequency.lower() == "quarterly" else "financial year"
    positives: list[str] = []
    concerns: list[str] = []
    actions: list[str] = []

    def val(key: str) -> float | None:
        return _latest_valid_val(metrics, key)

    def prev_val(key: str) -> float | None:
        if key not in metrics.columns:
            return None
        s = pd.to_numeric(metrics[key], errors="coerce").dropna()
        return float(s.iloc[-2]) if len(s) >= 2 else None

    revenue, profit = val("Revenue"), val("Net income")
    rg, ng = val("Revenue growth %"), val("Net income growth %")
    opm, prev_opm, nm = val("Operating margin %"), prev_val("Operating margin %"), val("Net margin %")
    cfo_ni, cum_cfo_ni = val("CFO / Net income"), val("Cumulative CFO / NI")
    debt_assets, interest_cov = val("Debt / Assets %"), val("Interest coverage")

    if revenue is not None:
        positives.append(f"Latest reported revenue is {_format_amount(revenue, unit_label)} for the {period_type} ended {date_text}.")
    if rg is not None:
        (positives if rg > 0 else concerns).append(f"Revenue changed {rg:+.1f}% versus the comparable prior period.")
    if profit is not None:
        (positives if profit >= 0 else concerns).append(f"Net profit is {_format_amount(profit, unit_label)}.")
    if ng is not None:
        (positives if ng > 0 else concerns).append(f"Net profit growth is {ng:+.1f}% versus the comparable prior period.")
    if opm is not None:
        if prev_opm is not None:
            delta = opm - prev_opm
            (positives if delta >= 0 else concerns).append(
                f"Operating margin is {opm:.1f}%, changing {delta:+.1f} percentage points from the previous available period."
            )
        else:
            positives.append(f"Operating margin is {opm:.1f}% in the latest available period.")
    if nm is not None:
        positives.append(f"Net margin is {nm:.1f}%.")
    if cum_cfo_ni is not None:
        (positives if cum_cfo_ni >= 0.85 else concerns).append(
            f"Multi-period cumulative cash conversion (ΣCFO / ΣNet Income) is {cum_cfo_ni:.2f}x."
        )
    elif cfo_ni is not None:
        (positives if cfo_ni >= 0.8 else concerns).append(f"Operating cash flow converts net profit at {cfo_ni:.2f}x.")
    if debt_assets is not None:
        (positives if debt_assets <= 40 else concerns).append(f"Debt represents {debt_assets:.1f}% of total assets.")
    if interest_cov is not None:
        (positives if interest_cov >= 2 else concerns).append(f"Operating-profit interest coverage is {interest_cov:.2f}x.")

    if efqrs and efqrs.get("score") is not None:
        s_val = efqrs["score"]
        s_band = efqrs.get("band", "")
        target = positives if s_val >= 65 else concerns if s_val < 50 else positives
        target.append(f"EFQRS scores {s_val:.1f}/100 ({s_band}), reflecting multi-statement financial quality and resilience.")
    if efsd and efsd.get("score") is not None:
        d_val = efsd["score"]
        d_band = efsd.get("band", "")
        if d_val >= 50:
            concerns.append(f"EFSD flags {d_val:.1f}/100 ({d_band}), indicating notable cross-statement friction.")
            actions.append("Reconcile the highest-scoring EFSD divergence signals directly against management commentary and footnotes.")
        else:
            positives.append(f"EFSD is {d_val:.1f}/100 ({d_band}), suggesting income, balance-sheet and cash-flow statements broadly corroborate.")

    if revenue is None:
        concerns.append("Revenue was not mapped; growth and margin interpretation is incomplete.")
        actions.append("Verify the sales/revenue line item and period headers in the provider response.")
    if profit is None:
        concerns.append("Net profit was not mapped; profitability conclusions are incomplete.")
        actions.append("Verify the net profit / profit after tax line item.")
    if cfo_ni is None and frequency.lower() == "annual":
        concerns.append("Cash conversion cannot be assessed because operating cash flow or net profit is unavailable for this period.")
        actions.append("Review the annual cash-flow statement and reconcile CFO to PAT.")
    if debt_assets is None and frequency.lower() == "annual":
        concerns.append("Balance-sheet leverage cannot be assessed from the mapped inputs.")
        actions.append("Verify total borrowings, total assets and statement basis.")
    if rg is not None and rg < 0:
        actions.append("Investigate volume, pricing, product mix and segment-level drivers of the revenue decline.")
    if ng is not None and ng < 0:
        actions.append("Bridge the change in profit through operating costs, other income, finance costs, tax and exceptional items.")
    if opm is not None and prev_opm is not None and opm < prev_opm:
        actions.append("Examine whether operating-margin compression is driven by input costs, employee expenses or pricing.")
    if not actions:
        actions.append("Compare the latest results with peer companies and verify material changes against original exchange filings.")

    alerts = research_alerts(metrics)
    high_efsd = bool(efsd and efsd.get("score") is not None and efsd["score"] >= 50)
    low_efqrs = bool(efqrs and efqrs.get("score") is not None and efqrs["score"] < 50)
    strong_efqrs = bool(efqrs and efqrs.get("score") is not None and efqrs["score"] >= 65)

    if any(a["Severity"] == "Review" for a in alerts) or high_efsd or low_efqrs:
        stance = "Cautious research stance"
        headline = f"{company_name}: financial quality or cross-statement signals require closer review"
    elif (strong_efqrs and not high_efsd) or (len(positives) >= 3 and len(concerns) <= 1):
        stance = "Favourable operating signals"
        headline = f"{company_name}: financial quality and cross-statement corroboration are broadly positive"
    elif len(positives) or len(concerns):
        stance = "Mixed / balanced research stance"
        headline = f"{company_name}: performance is mixed across available indicators"
    else:
        stance = "Insufficient data"
        headline = f"{company_name}: insufficient evidence for a research stance"

    traj_note = ""
    if trajectories:
        parts = [f"{k}: {v.get('direction', 'N/A')}" for k, v in trajectories.items()]
        traj_note = " Key trajectories — " + "; ".join(parts) + "."

    summary = (
        f"This assessment uses the latest mapped {frequency.lower()} observation dated {date_text} "
        f"from {source_label} (normalised to {unit_label}).{traj_note} "
        "It is a first-pass research-screening view based on heuristic quality/divergence metrics—not a target price, credit rating, or investment recommendation."
    )
    return {
        "stance": stance, "headline": headline, "summary": summary,
        "positives": positives, "concerns": concerns,
        "recommendations": actions, "alerts": alerts, "period": date_text,
    }


def ml_anomaly_screen(metrics: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    if metrics.empty:
        return pd.DataFrame(), "No financial history available."
    features = [c for c in ["Revenue growth %", "Net income growth %", "Net margin %",
                             "CFO / Net income", "Debt / Assets %"] if c in metrics]
    if len(features) < 2:
        return pd.DataFrame(), "Not enough independent financial indicators for the ML screen."
    work = metrics[["Period"] + features].replace([np.inf, -np.inf], np.nan).dropna()
    if len(work) < 12:
        return pd.DataFrame(), f"ML anomaly screen needs at least 12 complete periods; only {len(work)} are available."
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import RobustScaler
        x = SimpleImputer(strategy="median").fit_transform(work[features])
        x = RobustScaler().fit_transform(x)
        model = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
        model.fit(x)
        result = work.copy()
        result["Anomaly"] = model.predict(x) == -1
        result["Anomaly score"] = -model.decision_function(x)
        return result.sort_values("Anomaly score", ascending=False), (
            "Isolation Forest compares periods against the issuer's own history. An anomaly is a prompt for review, not evidence of fraud."
        )
    except Exception as exc:
        return pd.DataFrame(), f"ML screen unavailable: {type(exc).__name__}."


def equitylens_resilience_signal(metrics: pd.DataFrame) -> dict[str, Any]:
    """Legacy compact 4-factor EFRIS prototype retained for backward compatibility."""
    if metrics.empty:
        return {"score": None, "components": {}, "note": "No financial periods available."}
    components: dict[str, float] = {}
    rg, ng = _latest_valid_val(metrics, "Revenue growth %"), _latest_valid_val(metrics, "Net income growth %")
    if rg is not None and ng is not None:
        components["Growth"] = 25.0 if rg > 0 and ng > 0 else 16.0 if rg > 0 or ng > 0 else 4.0
    cfo_ni = _latest_valid_val(metrics, "CFO / Net income")
    if cfo_ni is not None:
        components["Cash conversion"] = (
            25.0 if cfo_ni >= 1.2 else 20.0 if cfo_ni >= 0.8 else 12.0 if cfo_ni >= 0.5 else 5.0 if cfo_ni >= 0 else 0.0
        )
    debt_assets = _latest_valid_val(metrics, "Debt / Assets %")
    if debt_assets is not None:
        components["Leverage"] = (
            25.0 if debt_assets <= 10 else 20.0 if debt_assets <= 25 else 14.0 if debt_assets <= 40 else 7.0 if debt_assets <= 60 else 0.0
        )
    nm_series = pd.to_numeric(metrics.get("Net margin %"), errors="coerce").dropna()
    if len(nm_series) >= 2:
        delta = float(nm_series.iloc[-1] - nm_series.iloc[-2])
        components["Margin trend"] = 25.0 if delta >= 2 else 20.0 if delta >= 0 else 12.0 if delta >= -2 else 5.0
    score = round(sum(components.values()) / len(components) * 4, 1) if len(components) >= 2 else None
    note = (
        "Legacy 0–100 screening signal superseded by EFQRS (5-component quality & resilience) and EFSD (cross-statement divergence)."
    )
    if len(components) < 2:
        note = "Insufficient input coverage to calculate the signal. At least two components are required."
    return {"score": score, "components": components, "note": note}

