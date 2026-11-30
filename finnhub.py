"""Small, defensive Finnhub REST client for EquityLens.

The token is supplied at runtime through Streamlit secrets or FINNHUB_API_KEY.
Never log request URLs: Finnhub authenticates with a query-string token.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests

BASE_URL = "https://finnhub.io/api/v1"


class FinnhubError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class FinnhubClient:
    api_key: str
    timeout: float = 8.0

    def get(self, path: str, **params: Any) -> Any:
        if not self.api_key:
            raise FinnhubError("Finnhub API key is not configured.")
        clean_params = {k: v for k, v in params.items() if v is not None}
        clean_params["token"] = self.api_key
        try:
            response = requests.get(
                f"{BASE_URL}/{path.lstrip('/')}",
                params=clean_params,
                timeout=self.timeout,
                headers={"Accept": "application/json", "User-Agent": "EquityLens/1.2"},
            )
        except requests.Timeout as exc:
            raise FinnhubError("Finnhub request timed out. Please retry.") from exc
        except requests.RequestException as exc:
            raise FinnhubError("Could not connect to Finnhub. Check the app's network connection.") from exc

        if response.status_code == 401:
            raise FinnhubError("Finnhub rejected the API key. Check the key in app Secrets.", 401)
        if response.status_code == 403:
            raise FinnhubError(
                "Finnhub returned 403: this endpoint or exchange may not be included in the current plan.", 403
            )
        if response.status_code == 429:
            raise FinnhubError("Finnhub rate limit reached. Wait briefly and retry.", 429)
        if response.status_code >= 400:
            raise FinnhubError(f"Finnhub returned HTTP {response.status_code}.", response.status_code)
        try:
            payload = response.json()
        except ValueError as exc:
            raise FinnhubError("Finnhub returned a non-JSON response.") from exc
        if isinstance(payload, dict) and payload.get("error"):
            raise FinnhubError(str(payload["error"])[:240])
        return payload

    def search(self, query: str) -> list[dict[str, Any]]:
        payload = self.get("search", q=query)
        rows = payload.get("result", []) if isinstance(payload, dict) else []
        return [row for row in rows if isinstance(row, dict) and row.get("symbol")]

    def profile(self, symbol: str) -> dict[str, Any]:
        payload = self.get("stock/profile2", symbol=symbol)
        return payload if isinstance(payload, dict) else {}

    def quote(self, symbol: str) -> dict[str, Any]:
        payload = self.get("quote", symbol=symbol)
        return payload if isinstance(payload, dict) else {}

    def financials(self, symbol: str, statement: str, frequency: str) -> dict[str, Any]:
        return self.get("stock/financials", symbol=symbol, statement=statement, freq=frequency)

    def metrics(self, symbol: str) -> dict[str, Any]:
        payload = self.get("stock/metric", symbol=symbol, metric="all")
        return payload if isinstance(payload, dict) else {}

    def peers(self, symbol: str) -> list[str]:
        payload = self.get("stock/peers", symbol=symbol)
        return payload if isinstance(payload, list) else []

    def candles(self, symbol: str, start_epoch: int, end_epoch: int) -> dict[str, Any]:
        payload = self.get(
            "stock/candle", symbol=symbol, resolution="D", **{"from": start_epoch, "to": end_epoch}
        )
        return payload if isinstance(payload, dict) else {}


def normalize_finnhub_financials(payload: dict[str, Any], statement_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalise Finnhub /stock/financials response (`data` list of period dicts) to display & long frames."""
    if not isinstance(payload, dict):
        return pd.DataFrame(), pd.DataFrame()
    records = payload.get("data")
    if not isinstance(records, list) or not records:
        return pd.DataFrame(), pd.DataFrame()

    display_df = pd.DataFrame(records)
    rows: list[dict[str, Any]] = []
    meta = {"period", "year", "quarter", "symbol", "accessNumber", "filingDate"}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        period = rec.get("period") or rec.get("endDate") or rec.get("date")
        if not period:
            continue
        for key, val in rec.items():
            if key in meta or val is None or isinstance(val, (dict, list)):
                continue
            num = pd.to_numeric(val, errors="coerce")
            if pd.isna(num):
                continue
            rows.append({
                "Period": period,
                "Statement": statement_name,
                "Line item": str(key),
                "Value": float(num),
                "Unit": "Provider unit",
                "Concept": str(key),
            })
    long_df = pd.DataFrame(rows)
    if not long_df.empty:
        long_df["Period"] = pd.to_datetime(long_df["Period"], errors="coerce")
        long_df["Value"] = pd.to_numeric(long_df["Value"], errors="coerce")
        long_df = long_df.dropna(subset=["Period", "Value"]).sort_values(["Period", "Line item"]).reset_index(drop=True)
    return display_df, long_df


def fetch_statement_bundle(client: FinnhubClient, symbol: str, frequency: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Fetch income, balance sheet and cash flow concurrently to reduce wait time."""
    requests_to_make = {"Income statement": "ic", "Balance sheet": "bs", "Cash flow": "cf"}
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(client.financials, symbol, code, frequency): name
                   for name, code in requests_to_make.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except FinnhubError as exc:
                errors[name] = str(exc)
    return results, errors


def fetch_company_overview(client: FinnhubClient, symbol: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Fetch profile, quote and key metrics concurrently."""
    jobs = {
        "profile": lambda: client.profile(symbol),
        "quote": lambda: client.quote(symbol),
        "metrics": lambda: client.metrics(symbol),
    }
    values: dict[str, Any] = {}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(fn): name for name, fn in jobs.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                values[name] = future.result()
            except FinnhubError as exc:
                errors[name] = str(exc)
    return values, errors
