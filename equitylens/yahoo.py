"""Yahoo Finance (yfinance) financial statement client and normaliser for EquityLens."""
from __future__ import annotations

from typing import Any
import pandas as pd

try:
    import yfinance as yf  # type: ignore
except ImportError:  # pragma: no cover
    yf = None


class YahooFinanceError(RuntimeError):
    pass


# Explicit mapping from Yahoo Finance statement line names to EquityLens canonical labels.
YAHOO_FIELD_MAP: dict[str, str] = {
    "Total Revenue": "Revenue",
    "Operating Revenue": "Revenue",
    "Total Expenses": "Total expenses",
    "Operating Expense": "Total expenses",
    "Operating Income": "Operating income",
    "EBIT": "Operating income",
    "Interest Expense": "Finance costs",
    "Interest Expense Non Operating": "Finance costs",
    "Reconciled Depreciation": "Depreciation",
    "Depreciation And Amortization": "Depreciation",
    "Pretax Income": "Profit before tax",
    "Tax Provision": "Income tax expense",
    "Net Income": "Net income",
    "Net Income Common Stockholders": "Net income",
    "Basic EPS": "EPS",
    "Diluted EPS": "EPS",
    "Total Assets": "Total assets",
    "Stockholders Equity": "Total equity",
    "Common Stock Equity": "Total equity",
    "Total Equity Gross Minority Interest": "Total equity",
    "Total Debt": "Borrowings",
    "Long Term Debt": "Long-term debt",
    "Long Term Debt And Capital Lease Obligation": "Long-term debt",
    "Current Debt": "Short-term debt",
    "Current Debt And Capital Lease Obligation": "Short-term debt",
    "Current Assets": "Current assets",
    "Current Liabilities": "Current liabilities",
    "Cash And Cash Equivalents": "Cash",
    "Cash Cash Equivalents And Short Term Investments": "Cash",
    "Accounts Receivable": "Receivables",
    "Receivables": "Receivables",
    "Inventory": "Inventory",
    "Accounts Payable": "Trade payables",
    "Net PPE": "Fixed assets",
    "Operating Cash Flow": "Operating cash flow",
    "Cash Flow From Continuing Operating Activities": "Operating cash flow",
    "Investing Cash Flow": "Investing cash flow",
    "Financing Cash Flow": "Financing cash flow",
    "Free Cash Flow": "Free cash flow",
    "Capital Expenditure": "Capital expenditure",
    "Changes In Cash": "Net cash flow",
}

_UNSCALED_LABELS = {
    "Basic EPS", "Diluted EPS", "EPS", "Basic Average Shares", "Diluted Average Shares",
    "Tax Rate For Calcs", "Operating margin %", "Tax rate %",
}


def scale_factor_for_currency(currency: str) -> tuple[float, str]:
    """Scale raw monetary units to ₹ crore (INR) or USD million (USD/global)."""
    curr = str(currency or "").strip().upper()
    if curr == "INR":
        return 1e7, "₹ crore"
    if curr in {"USD", "EUR", "GBP"}:
        return 1e6, f"{curr} million"
    return 1e6, f"{curr or 'Provider'} million"


def normalize_yahoo_table(
    df: pd.DataFrame | None,
    statement_name: str,
    currency: str = "INR",
    limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a yfinance statement DataFrame (rows=items, cols=timestamps) into display & long frames."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(), pd.DataFrame()

    divisor, unit_label = scale_factor_for_currency(currency)
    work = df.copy()

    # Sort period columns chronologically and keep latest `limit` periods.
    col_dates: list[tuple[Any, pd.Timestamp]] = []
    for col in work.columns:
        dt = pd.to_datetime(col, errors="coerce")
        if pd.notna(dt):
            col_dates.append((col, pd.Timestamp(dt).tz_localize(None) if getattr(dt, "tzinfo", None) else pd.Timestamp(dt)))
    if not col_dates:
        return pd.DataFrame(), pd.DataFrame()

    col_dates.sort(key=lambda item: item[1])
    if limit and limit > 0 and len(col_dates) > limit:
        col_dates = col_dates[-limit:]

    long_rows: list[dict[str, Any]] = []
    display_rows: list[dict[str, Any]] = []
    period_headers = [dt.strftime("%b %Y") for _, dt in col_dates]

    for idx_label, row in work.iterrows():
        raw_label = str(idx_label).strip()
        if not raw_label:
            continue
        mapped_label = YAHOO_FIELD_MAP.get(raw_label, raw_label)
        is_unscaled = raw_label in _UNSCALED_LABELS or mapped_label in _UNSCALED_LABELS or "eps" in raw_label.lower() or "rate" in raw_label.lower()

        disp_rec: dict[str, Any] = {"Particulars": raw_label}
        has_any = False
        for (orig_col, dt), header in zip(col_dates, period_headers):
            val = pd.to_numeric(row.get(orig_col), errors="coerce")
            if pd.isna(val):
                disp_rec[header] = None
                continue
            scaled = float(val) if is_unscaled else round(float(val) / divisor, 2)
            disp_rec[header] = scaled
            has_any = True
            long_rows.append({
                "Period": dt,
                "Statement": statement_name,
                "Line item": mapped_label,
                "Value": scaled,
                "Unit": "Per share / ratio" if is_unscaled else unit_label,
                "Concept": raw_label,
            })
        if has_any:
            display_rows.append(disp_rec)

    display_df = pd.DataFrame(display_rows)
    long_df = pd.DataFrame(long_rows)
    if not long_df.empty:
        long_df["Period"] = pd.to_datetime(long_df["Period"], errors="coerce")
        long_df["Value"] = pd.to_numeric(long_df["Value"], errors="coerce")
        long_df = long_df.dropna(subset=["Period", "Value"]).sort_values(["Period", "Line item"])
        long_df = long_df.drop_duplicates(["Period", "Statement", "Line item"], keep="last").reset_index(drop=True)
    return display_df, long_df


def fetch_yahoo_statements(
    candidates: tuple[str, ...] | list[str],
    frequency: str = "annual",
    limit: int = 5,
    default_currency: str = "INR",
) -> dict[str, Any]:
    """Fetch income, balance sheet, and cash flow from yfinance across candidate exchange symbols."""
    if yf is None:
        raise YahooFinanceError("yfinance is not installed. Run `pip install -r requirements.txt`.")

    freq = str(frequency or "annual").strip().lower()
    last_error = None

    for ticker_symbol in candidates:
        try:
            ticker = yf.Ticker(ticker_symbol)
            info: dict[str, Any] = {}
            try:
                info = ticker.info or {}
            except Exception:
                info = {}

            currency = str(info.get("financialCurrency") or info.get("currency") or default_currency).upper()
            company_name = str(info.get("longName") or info.get("shortName") or ticker_symbol)
            sector = str(info.get("sector") or "")
            industry = str(info.get("industry") or "")

            if freq == "quarterly":
                inc = ticker.quarterly_income_stmt
                bal = ticker.quarterly_balance_sheet
                cf = ticker.quarterly_cashflow
            else:
                inc = ticker.income_stmt
                bal = ticker.balance_sheet
                cf = ticker.cashflow

            raw_tables: dict[str, pd.DataFrame] = {}
            normalized: dict[str, pd.DataFrame] = {}
            for key, df_raw, stmt_name in (
                ("income", inc, "Income statement"),
                ("balance", bal, "Balance sheet"),
                ("cashflow", cf, "Cash flow"),
            ):
                disp, norm = normalize_yahoo_table(df_raw, stmt_name, currency=currency, limit=limit)
                if not disp.empty and not norm.empty:
                    raw_tables[key] = disp
                    normalized[key] = norm

            if normalized:
                _, unit_label = scale_factor_for_currency(currency)
                return {
                    "symbol": ticker_symbol,
                    "company_name": company_name,
                    "sector_text": f"{sector} / {industry}".strip(" /"),
                    "currency": currency,
                    "unit_label": unit_label,
                    "raw_tables": raw_tables,
                    "normalized": normalized,
                }
        except Exception as exc:
            last_error = str(exc)

    raise YahooFinanceError(last_error or f"Yahoo Finance returned no financial statements for {', '.join(candidates)}.")
