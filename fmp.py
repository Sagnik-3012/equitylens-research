"""Financial Modeling Prep (FMP Stable API) client and normaliser for EquityLens."""
from __future__ import annotations

import os
from typing import Any
import pandas as pd
import requests

BASE_URL = "https://financialmodelingprep.com/stable"


class FMPError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


FMP_FIELD_LABELS: dict[str, str] = {
    "revenue": "Revenue",
    "costAndExpenses": "Total expenses",
    "operatingExpenses": "Total expenses",
    "operatingIncome": "Operating income",
    "ebit": "Operating income",
    "interestExpense": "Finance costs",
    "depreciationAndAmortization": "Depreciation",
    "incomeBeforeTax": "Profit before tax",
    "incomeTaxExpense": "Income tax expense",
    "netIncome": "Net income",
    "eps": "EPS",
    "epsDiluted": "EPS",
    "totalAssets": "Total assets",
    "totalStockholdersEquity": "Total equity",
    "totalEquity": "Total equity",
    "totalDebt": "Borrowings",
    "shortTermDebt": "Short-term debt",
    "longTermDebt": "Long-term debt",
    "totalCurrentAssets": "Current assets",
    "totalCurrentLiabilities": "Current liabilities",
    "cashAndCashEquivalents": "Cash",
    "cashAndShortTermInvestments": "Cash",
    "netReceivables": "Receivables",
    "accountsReceivables": "Receivables",
    "inventory": "Inventory",
    "accountPayables": "Trade payables",
    "propertyPlantEquipmentNet": "Fixed assets",
    "netCashProvidedByOperatingActivities": "Operating cash flow",
    "operatingCashFlow": "Operating cash flow",
    "netCashProvidedByInvestingActivities": "Investing cash flow",
    "netCashProvidedByFinancingActivities": "Financing cash flow",
    "netChangeInCash": "Net cash flow",
    "freeCashFlow": "Free cash flow",
    "capitalExpenditure": "Capital expenditure",
    "grossProfit": "Gross profit",
    "ebitda": "EBITDA",
}

_EXCLUDED_FIELDS = {
    "date", "symbol", "reportedCurrency", "cik", "filingDate", "acceptedDate",
    "fiscalYear", "period", "link", "finalLink", "calendarYear",
}
_UNSCALED_FIELDS = {"eps", "epsDiluted", "weightedAverageShsOut", "weightedAverageShsOutDil"}


def get_fmp_key() -> str:
    try:
        import streamlit as st
        key = str(st.secrets.get("FMP_API_KEY", os.getenv("FMP_API_KEY", "")) or "").strip()
    except Exception:
        key = str(os.getenv("FMP_API_KEY", "") or "").strip()
    if not key:
        raise FMPError("FMP_API_KEY is missing from Streamlit Secrets.")
    return key


class FMPClient:
    """REST client for FMP's /stable/ endpoints with clear free-tier error handling."""

    def __init__(self, api_key: str, timeout: float = 15.0):
        self.api_key = str(api_key or "").strip()
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json", "User-Agent": "EquityLens/1.2"})

    def _get(self, endpoint: str, params: dict[str, Any]) -> Any:
        if not self.api_key:
            raise FMPError("FMP API key is missing.")
        query = dict(params)
        query["apikey"] = self.api_key
        try:
            response = self.session.get(f"{BASE_URL}/{endpoint.lstrip('/')}", params=query, timeout=self.timeout)
        except requests.Timeout as exc:
            raise FMPError("FMP request timed out.") from exc
        except requests.RequestException as exc:
            raise FMPError(f"FMP connection error: {exc}") from exc

        if response.status_code == 401:
            raise FMPError("FMP rejected the API key. Check FMP_API_KEY in Secrets.", 401)
        if response.status_code in {402, 403}:
            raise FMPError(
                f"FMP returned HTTP {response.status_code}: this symbol or exchange (.NS/.BO) "
                "is restricted on the free FMP plan.",
                response.status_code,
            )
        if response.status_code == 429:
            raise FMPError("FMP daily rate limit reached (HTTP 429).", 429)
        if response.status_code >= 400:
            raise FMPError(f"FMP returned HTTP {response.status_code}: {response.text[:200]}", response.status_code)

        try:
            data = response.json()
        except ValueError as exc:
            raise FMPError("FMP returned non-JSON data.") from exc
        if isinstance(data, dict) and data.get("Error Message"):
            raise FMPError(str(data["Error Message"])[:240])
        return data

    def quote(self, symbol: str) -> dict[str, Any]:
        sym = symbol.strip().upper()
        data = self._get("quote", {"symbol": sym})
        if not isinstance(data, list) or not data:
            raise FMPError(f"FMP returned no quote for {sym}.")
        q = data[0]
        price = q.get("price")
        if price is None:
            raise FMPError(f"FMP quote for {sym} contained no price.")
        currency = "INR" if sym.endswith((".NS", ".BO")) else str(q.get("currency") or "USD")
        return {
            "price": float(price),
            "change": float(q["change"]) if q.get("change") is not None else None,
            "change_pct": float(q["changesPercentage"]) if q.get("changesPercentage") is not None else None,
            "previous_close": float(q["previousClose"]) if q.get("previousClose") is not None else None,
            "high": float(q["dayHigh"]) if q.get("dayHigh") is not None else None,
            "low": float(q["dayLow"]) if q.get("dayLow") is not None else None,
            "currency": currency,
            "status": "Available",
            "timestamp": str(q.get("timestamp", "Latest quote")),
            "provider": "FMP",
            "provider_symbol": sym,
        }

    def statement(self, symbol: str, statement: str, frequency: str = "annual", limit: int = 5) -> list[dict[str, Any]]:
        endpoints = {
            "income": "income-statement",
            "balance": "balance-sheet-statement",
            "cashflow": "cash-flow-statement",
        }
        if statement not in endpoints:
            raise FMPError(f"Unsupported statement type: {statement}")
        freq = str(frequency or "annual").strip().lower()
        if freq in {"quarterly", "quarter"}:
            fmp_period = "quarter"
        elif freq == "annual":
            fmp_period = "annual"
        else:
            raise FMPError("Frequency must be annual or quarterly.")

        data = self._get(endpoints[statement], {
            "symbol": symbol.strip().upper(),
            "period": fmp_period,
            "limit": int(limit),
        })
        if not isinstance(data, list):
            raise FMPError(f"Unexpected FMP response format: {str(data)[:200]}")
        return data


def normalize_fmp_records(
    records: list[dict[str, Any]],
    statement_name: str,
    target_currency: str | None = None,
) -> pd.DataFrame:
    """Normalise FMP statement records into EquityLens canonical long format.

    Monetary amounts are scaled to ₹ crore (for INR) or USD million (for USD/global)
    so FMP aligns with Screener/Fincrux/Yahoo conventions.
    """
    rows: list[dict[str, Any]] = []
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        period = rec.get("date") or rec.get("fiscalDateEnding") or rec.get("calendarYear")
        if not period:
            continue
        curr = str(rec.get("reportedCurrency") or target_currency or "USD").strip().upper()
        divisor = 1e7 if curr == "INR" else 1e6
        unit_label = "₹ crore" if curr == "INR" else f"{curr} million"

        for field, val in rec.items():
            if field in _EXCLUDED_FIELDS or val is None or isinstance(val, (dict, list)):
                continue
            numeric = pd.to_numeric(val, errors="coerce")
            if pd.isna(numeric):
                continue
            label = FMP_FIELD_LABELS.get(field, field)
            is_unscaled = field in _UNSCALED_FIELDS
            scaled = float(numeric) if is_unscaled else round(float(numeric) / divisor, 2)
            rows.append({
                "Period": period,
                "Statement": statement_name,
                "Line item": label,
                "Value": scaled,
                "Unit": "Per share / count" if is_unscaled else unit_label,
                "Concept": field,
            })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["Period"] = pd.to_datetime(frame["Period"], errors="coerce")
        frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce")
        frame = frame.dropna(subset=["Period", "Value"]).sort_values(["Period", "Line item"])
        frame = frame.drop_duplicates(["Period", "Statement", "Line item"], keep="last").reset_index(drop=True)
    return frame


def fetch_statement(symbol: str, statement: str, period: str = "annual", limit: int = 5) -> list[dict[str, Any]]:
    """Backward-compatible wrapper using Streamlit Secrets or FMP_API_KEY env var."""
    client = FMPClient(get_fmp_key())
    return client.statement(symbol, statement, frequency=period, limit=limit)


def fetch_all_statements(symbol: str, period: str = "annual", limit: int = 5) -> dict[str, list[dict[str, Any]]]:
    client = FMPClient(get_fmp_key())
    return {
        "income_statement": client.statement(symbol, "income", period, limit),
        "balance_sheet": client.statement(symbol, "balance", period, limit),
        "cash_flow_statement": client.statement(symbol, "cashflow", period, limit),
    }
