"""Market-data helpers: Yahoo chart endpoint (NSE/BSE & global) and Finnhub quote parser."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable
from zoneinfo import ZoneInfo
import time
import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")


def _quote_status(epoch: int | float | None) -> tuple[str, str]:
    if not epoch:
        return "Timestamp unavailable", "Unknown"
    dt = datetime.fromtimestamp(float(epoch), tz=timezone.utc).astimezone(IST)
    age = max(0, int(time.time() - float(epoch)))
    if age <= 120:
        status = "Recent provider update"
    elif age <= 900:
        status = "Possibly delayed"
    else:
        status = "Last available quote"
    return dt.strftime("%d %b %Y, %I:%M:%S %p IST"), status


def finnhub_quote(payload: dict, symbol: str = "", currency: str = "USD") -> dict:
    price = payload.get("c")
    previous = payload.get("pc")
    if not price:
        raise ValueError("Finnhub did not return a current price for this symbol.")
    ts, status = _quote_status(payload.get("t"))
    return {
        "price": float(price),
        "previous_close": float(previous) if previous else None,
        "change": float(payload["d"]) if payload.get("d") is not None else None,
        "change_pct": float(payload["dp"]) if payload.get("dp") is not None else None,
        "high": payload.get("h"),
        "low": payload.get("l"),
        "open": payload.get("o"),
        "timestamp": ts,
        "status": status,
        "provider": "Finnhub",
        "provider_symbol": symbol,
        "currency": currency,
    }


def yahoo_quote(yahoo_symbol: str, timeout: float = 8.0, range_str: str = "1y") -> tuple[dict, pd.DataFrame]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
    response = requests.get(
        url,
        params={"range": range_str, "interval": "1d"},
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    chart = response.json().get("chart", {})
    if chart.get("error") or not chart.get("result"):
        raise ValueError(f"Yahoo Finance returned no chart data for {yahoo_symbol}.")
    item = chart["result"][0]
    meta = item.get("meta", {})
    values = item.get("indicators", {}).get("quote", [{}])[0]
    ts = item.get("timestamp", [])
    frame = pd.DataFrame({
        "Date": pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Kolkata"),
        "Open": values.get("open", []),
        "High": values.get("high", []),
        "Low": values.get("low", []),
        "Close": values.get("close", []),
        "Volume": values.get("volume", []),
    }).dropna(subset=["Close"])

    price = meta.get("regularMarketPrice")
    if price is None and not frame.empty:
        price = float(frame["Close"].iloc[-1])
    previous = meta.get("previousClose") or meta.get("chartPreviousClose")
    if previous is None and len(frame) >= 2:
        previous = float(frame["Close"].iloc[-2])

    timestamp = meta.get("regularMarketTime")
    stamp, status = _quote_status(timestamp)
    if not timestamp and not frame.empty:
        stamp, status = _quote_status(frame["Date"].iloc[-1].timestamp())
    if price is None:
        raise ValueError(f"Yahoo Finance returned no usable price for {yahoo_symbol}.")

    quote = {
        "price": float(price),
        "previous_close": float(previous) if previous else None,
        "change": float(price) - float(previous) if previous else None,
        "change_pct": ((float(price) / float(previous)) - 1.0) * 100.0 if previous else None,
        "high": meta.get("regularMarketDayHigh"),
        "low": meta.get("regularMarketDayLow"),
        "open": meta.get("regularMarketOpen"),
        "52w_high": meta.get("fiftyTwoWeekHigh"),
        "52w_low": meta.get("fiftyTwoWeekLow"),
        "timestamp": stamp,
        "status": status,
        "provider": "Yahoo Finance",
        "provider_symbol": yahoo_symbol,
        "company_name": meta.get("longName") or meta.get("shortName") or "",
        "currency": meta.get("currency", "INR" if yahoo_symbol.endswith((".NS", ".BO")) else "USD"),
    }
    return quote, frame


def yahoo_quote_with_fallback(candidates: Iterable[str], timeout: float = 8.0, range_str: str = "1y") -> tuple[dict, pd.DataFrame]:
    """Try candidate Yahoo Finance tickers in order (e.g., INFY.NS then INFY.BO)."""
    errors: list[str] = []
    for sym in candidates:
        try:
            return yahoo_quote(sym, timeout=timeout, range_str=range_str)
        except Exception as exc:
            errors.append(f"{sym}: {exc}")
    raise ValueError(" | ".join(errors) or "No Yahoo Finance candidate tickers provided.")


def yahoo_ticker_from_input(query: str) -> str:
    ticker = query.strip().upper()
    if ticker.endswith(".NS") or ticker.endswith(".BO"):
        return ticker
    return f"{ticker}.NS"
