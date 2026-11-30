"""Fincrux API client and robust response normalisation for EquityLens."""
from __future__ import annotations

from datetime import datetime
from typing import Any
import re

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://api.fincrux.org"


class FincruxError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class FincruxClient:
    """Small REST client using Fincrux's documented api_key query parameter."""

    def __init__(self, api_key: str, timeout: float = 15.0):
        self.api_key = str(api_key or "").strip()
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "EquityLens/1.2 academic research",
        })

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise FincruxError("Fincrux API key is missing. Add FINCRUX_API_KEY in Streamlit Secrets.")
        query = dict(params or {})
        query["api_key"] = self.api_key
        try:
            response = self.session.get(
                f"{BASE_URL}/{path.lstrip('/')}", params=query, timeout=self.timeout
            )
        except requests.Timeout as exc:
            raise FincruxError("Fincrux request timed out. Please retry.") from exc
        except requests.RequestException as exc:
            raise FincruxError("Could not connect to Fincrux. Check provider availability.") from exc

        if response.status_code == 401:
            raise FincruxError("Fincrux rejected the API key. Check Streamlit Secrets.", 401)
        if response.status_code == 403:
            raise FincruxError("Fincrux denied this request. Check API-key permissions.", 403)
        if response.status_code == 404:
            raise FincruxError("Fincrux has no matching company or statement for this symbol/basis.", 404)
        if response.status_code == 429:
            raise FincruxError(
                "Fincrux API rate limit reached. The free Hobby plan allows 5 financial-data calls per day.", 429
            )
        if response.status_code >= 400:
            raise FincruxError(f"Fincrux returned HTTP {response.status_code}.", response.status_code)
        try:
            payload = response.json()
        except ValueError as exc:
            raise FincruxError("Fincrux returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise FincruxError("Fincrux returned an unexpected response format.")
        return payload

    def search_company(self, query: str) -> list[dict[str, Any]]:
        safe_query = str(query or "").strip().upper().replace(".NS", "").replace(".BO", "")
        if not safe_query:
            return []
        path = f"api/search/{requests.utils.quote(safe_query, safe='')}"
        payload = self._get(path)
        rows = payload.get("search_results", [])
        if not isinstance(rows, list):
            return []
        return [r for r in rows if isinstance(r, dict) and r.get("trading_symbol")]

    def company_financials(
        self, symbol: str, statement_type: str = "consolidated", force_update: bool = False
    ) -> dict[str, Any]:
        basis = str(statement_type).strip().lower()
        if basis not in {"standalone", "consolidated"}:
            raise ValueError("statement_type must be standalone or consolidated")
        path = f"api/financials/{requests.utils.quote(symbol.strip().upper(), safe='')}"
        payload = self._get(path, {
            "statement_type": basis,
            "force_update": str(bool(force_update)).lower(),
        })
        success = str(payload.get("success", "true")).lower()
        if success not in {"true", "1", "yes"}:
            raise FincruxError(str(payload.get("message") or "Fincrux could not retrieve company financials."))
        return payload

    def company_financials_with_fallback(
        self,
        query: str,
        statement_type: str = "consolidated",
        force_update: bool = False,
    ) -> tuple[dict[str, Any], str, str]:
        """Fetch financials minimising API calls (critical on the 5/day Hobby plan).

        1. Try direct symbol with requested basis first (1 call).
        2. On HTTP 404, try the alternate accounting basis (consolidated <-> standalone).
        3. Only call /api/search if direct lookup failed, then retry resolved symbol.
        Returns (payload, resolved_symbol, actual_basis).
        """
        clean = str(query or "").strip().upper().replace(".NS", "").replace(".BO", "")
        if not clean:
            raise FincruxError("Symbol is empty.")

        primary_basis = "standalone" if str(statement_type).strip().lower() == "standalone" else "consolidated"
        alt_basis = "consolidated" if primary_basis == "standalone" else "standalone"

        def _try_symbol(sym: str) -> tuple[dict[str, Any], str] | None:
            for basis in (primary_basis, alt_basis):
                try:
                    payload = self.company_financials(sym, statement_type=basis, force_update=force_update)
                    data = payload.get("data", {})
                    if isinstance(data, dict) and any(
                        data.get(k) for k in ("profit_and_loss", "profit_loss", "balance_sheet", "cash_flows", "quarterly_results", "quaterly_results")
                    ):
                        return payload, basis
                except FincruxError as exc:
                    if exc.status_code == 404:
                        continue
                    raise
            return None

        direct = _try_symbol(clean)
        if direct is not None:
            return direct[0], clean, direct[1]

        matches = self.search_company(clean)
        if matches:
            exact = [m for m in matches if str(m.get("trading_symbol", "")).upper() == clean]
            chosen = exact[0] if exact else matches[0]
            resolved_sym = str(chosen.get("trading_symbol", "")).strip().upper()
            if resolved_sym and resolved_sym != clean:
                found = _try_symbol(resolved_sym)
                if found is not None:
                    return found[0], resolved_sym, found[1]

        raise FincruxError(
            f"Fincrux has no consolidated or standalone statements for '{clean}'.", 404
        )

    def company_historicals(self, symbol: str) -> pd.DataFrame:
        """Fetch optional historical OHLCV data from Fincrux if available on the user's plan."""
        clean = str(symbol or "").strip().upper().replace(".NS", "").replace(".BO", "")
        path = f"api/historicals/{requests.utils.quote(clean, safe='')}"
        payload = self._get(path)
        records = _as_records(payload.get("data") or payload.get("historicals") or payload)
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        date_col = next((c for c in df.columns if str(c).lower() in {"date", "timestamp", "time"}), None)
        close_col = next((c for c in df.columns if str(c).lower() in {"close", "price", "adj_close"}), None)
        if not date_col or not close_col:
            return pd.DataFrame()
        out = pd.DataFrame({
            "Date": pd.to_datetime(df[date_col], errors="coerce"),
            "Close": pd.to_numeric(df[close_col], errors="coerce"),
        }).dropna().sort_values("Date").reset_index(drop=True)
        return out


def _clean_label_text(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s*[+\-]\s*$", "", text).strip()
    return text


def _clean_number(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip()
    if not text or text.upper() in {"-", "—", "NA", "N/A", "NM", "N.M.", "NULL"}:
        return np.nan
    negative = text.startswith("(") and text.endswith(")")
    text = (text.replace(",", "").replace("₹", "").replace("Rs.", "")
            .replace("Rs", "").replace("Cr.", "").replace("Cr", ""))
    text = text.replace("%", "").replace("x", "")
    text = re.sub(r"[^0-9.\-]", "", text)
    if not text or text in {"-", ".", "-."}:
        return np.nan
    try:
        number = float(text)
        return -number if negative else number
    except ValueError:
        return np.nan


def _period(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() in {"TTM", "LTM", "CURRENT", "LATEST"}:
        return None
    fy = re.search(r"(?:FY\s*)?(20\d{2})\s*[-/]\s*(\d{2,4})", text, re.I)
    if fy:
        end_year = int(fy.group(2))
        if end_year < 100:
            end_year += 2000
        return pd.Timestamp(end_year, 3, 31)
    fy_only = re.fullmatch(r"FY\s*(20\d{2})", text, re.I)
    if fy_only:
        return pd.Timestamp(int(fy_only.group(1)), 3, 31)
    quarter = re.search(r"Q([1-4])\s*(?:FY)?\s*(20\d{2})", text, re.I)
    if quarter:
        q, fy_year = int(quarter.group(1)), int(quarter.group(2))
        month = {1: 6, 2: 9, 3: 12, 4: 3}[q]
        year = fy_year if q == 4 else fy_year - 1
        return pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    for fmt in ("%b %Y", "%B %Y", "%b-%Y", "%b-%y", "%B-%Y", "%b %y"):
        try:
            parsed = datetime.strptime(text, fmt)
            return pd.Timestamp(parsed.year, parsed.month, 1) + pd.offsets.MonthEnd(0)
        except ValueError:
            continue
    parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    return None if pd.isna(parsed) else pd.Timestamp(parsed)


_PERIOD_KEYS = {
    "period", "date", "report_date", "reporting_date", "end_date", "year_end",
    "financial_year", "fy", "quarter", "year", "as_on", "as_of", "ended",
}
_LABEL_KEYS = {
    "category", "particular", "particulars", "item", "line_item", "line item",
    "metric", "name", "description", "head", "label", "parameter",
}
_VALUE_KEYS = {"value", "amount", "val", "figure", "reported_value"}
_META_KEYS = _PERIOD_KEYS | _LABEL_KEYS | _VALUE_KEYS | {
    "unit", "units", "currency", "note", "notes", "frequency", "statement_type"
}


def _key_lookup(row: dict[str, Any], options: set[str]) -> str | None:
    for key in row:
        if str(key).strip().lower() in options:
            return key
    return None


def _as_records(section: Any) -> list[dict[str, Any]]:
    if isinstance(section, list):
        return [item for item in section if isinstance(item, dict)]
    if isinstance(section, dict):
        for key in ("rows", "items", "results", "data", "records"):
            value = section.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [
            {"period": period_key, **values}
            for period_key, values in section.items() if isinstance(values, dict)
        ]
    return []


def extract_fincrux_quote(payload: dict[str, Any], symbol: str = "") -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Extract current price and top valuation ratios from a Fincrux financials payload."""
    if not isinstance(payload, dict):
        return None, {}
    data = payload.get("data", {})
    if not isinstance(data, dict):
        return None, {}
    raw_ratios = data.get("top_ratios") or data.get("key_metrics") or {}
    ratios: dict[str, str] = {}
    if isinstance(raw_ratios, dict):
        for k, v in raw_ratios.items():
            if v is not None and str(v).strip():
                ratios[str(k).strip()] = str(v).strip()
    elif isinstance(raw_ratios, list):
        for item in raw_ratios:
            if isinstance(item, dict):
                k = item.get("name") or item.get("label") or item.get("metric")
                v = item.get("value") or item.get("val")
                if k and v is not None:
                    ratios[str(k).strip()] = str(v).strip()

    price = None
    for k, v in ratios.items():
        if "current price" in k.lower() or k.lower() in {"price", "cmp"}:
            num = _clean_number(v)
            if pd.notna(num) and num > 0:
                price = float(num)
                break
    if price is None:
        return None, ratios

    quote = {
        "price": price,
        "previous_close": None,
        "change": None,
        "change_pct": None,
        "high": None,
        "low": None,
        "currency": "INR",
        "status": "Provider snapshot",
        "timestamp": "Fincrux financials snapshot",
        "provider": "Fincrux",
        "provider_symbol": symbol or str(payload.get("symbol", "")),
    }
    return quote, ratios


def normalize_fincrux_section(section: Any, statement_name: str) -> pd.DataFrame:
    """Normalise Fincrux table arrays, including Category + month-column layout."""
    records = _as_records(section)
    rows: list[dict[str, Any]] = []
    for record in records:
        period_key = _key_lookup(record, _PERIOD_KEYS)
        label_key = _key_lookup(record, _LABEL_KEYS)
        value_key = _key_lookup(record, _VALUE_KEYS)
        period_value = _period(record.get(period_key)) if period_key else None
        unit_key = next((k for k in record if str(k).strip().lower() in {"unit", "units", "currency"}), None)
        unit = record.get(unit_key) if unit_key else "₹ crore"

        # Long format: period, category/label, value.
        if period_value is not None and label_key and value_key:
            number = _clean_number(record.get(value_key))
            if pd.notna(number):
                rows.append({"Period": period_value, "Statement": statement_name,
                             "Line item": _clean_label_text(record.get(label_key)), "Value": number, "Unit": unit})
            continue

        # Wide format: one period per row, data fields as columns.
        if period_value is not None:
            for key, value in record.items():
                if str(key).strip().lower() in _META_KEYS:
                    continue
                number = _clean_number(value)
                if pd.notna(number):
                    rows.append({"Period": period_value, "Statement": statement_name,
                                 "Line item": _clean_label_text(key), "Value": number, "Unit": unit})
            continue

        # Displayed-table form: one row per Category, date headers ('Mar 2024') as columns.
        if label_key:
            for key, value in record.items():
                if key == label_key or str(key).strip().lower() in _META_KEYS:
                    continue
                date_value = _period(key)
                number = _clean_number(value)
                if date_value is not None and pd.notna(number):
                    rows.append({"Period": date_value, "Statement": statement_name,
                                 "Line item": _clean_label_text(record.get(label_key)), "Value": number, "Unit": unit})

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["Period"] = pd.to_datetime(frame["Period"], errors="coerce")
        frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce")
        frame = frame.dropna(subset=["Period", "Value"])
        frame = frame.sort_values(["Period", "Line item"]).drop_duplicates(
            ["Period", "Statement", "Line item"], keep="last"
        ).reset_index(drop=True)
    return frame


def normalize_fincrux_payload(
    payload: dict[str, Any], frequency: str
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Return normalised statement frames and raw tables for the selected frequency."""
    data = payload.get("data", {}) if isinstance(payload, dict) else {}
    if not isinstance(data, dict):
        return {}, {}

    if frequency.lower() == "quarterly":
        candidates = {
            "Quarterly results": (data.get("quarterly_results") or data.get("quaterly_results")
                                   or data.get("quarterly_result") or []),
        }
    else:
        candidates = {
            "Profit and loss": data.get("profit_and_loss") or data.get("profit_loss") or [],
            "Balance sheet": data.get("balance_sheet") or [],
            "Cash flow": data.get("cash_flows") or data.get("cash_flow") or [],
            "Financial ratios": data.get("ratios") or [],
        }

    normalised: dict[str, pd.DataFrame] = {}
    raw_tables: dict[str, pd.DataFrame] = {}
    for name, section in candidates.items():
        rows = _as_records(section)
        if rows:
            raw_tables[name] = pd.DataFrame(rows)
        frame = normalize_fincrux_section(section, name)
        if not frame.empty:
            normalised[name] = frame
    return normalised, raw_tables
