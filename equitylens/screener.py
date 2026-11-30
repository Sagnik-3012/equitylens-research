"""Dedicated Screener.in client and HTML financial-statement parser for Indian equities."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import re

import numpy as np
import pandas as pd
import requests
from lxml import html as lxml_html

from equitylens.fincrux import _period

SCREENER_BASE = "https://www.screener.in"

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
    "Referer": "https://www.screener.in/",
}


class ScreenerError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ScreenerResult:
    symbol: str
    company_name: str
    url: str
    basis: str
    top_ratios: dict[str, Any] = field(default_factory=dict)
    price: float | None = None
    sector_text: str = ""
    raw_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    normalized: dict[str, pd.DataFrame] = field(default_factory=dict)


def _clean_text(text: str) -> str:
    text = str(text or "").replace("\xa0", " ").replace("\u20b9", "₹")
    text = re.sub(r"\s+", " ", text).strip()
    # Screener appends "+" or "-" button markers to expandable rows (e.g., "Sales +").
    text = re.sub(r"\s*[+\-]\s*$", "", text).strip()
    return text


def _clean_number(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip()
    if not text or text.upper() in {"-", "—", "–", "NA", "N/A", "NM", "NULL", ""}:
        return np.nan
    negative = text.startswith("(") and text.endswith(")")
    text = (
        text.replace(",", "")
        .replace("₹", "")
        .replace("Rs.", "")
        .replace("Rs", "")
        .replace("Cr.", "")
        .replace("Cr", "")
        .replace("%", "")
    )
    text = re.sub(r"[^0-9.\-]", "", text)
    if not text or text in {"-", ".", "-."}:
        return np.nan
    try:
        num = float(text)
        return -num if negative else num
    except ValueError:
        return np.nan


def _parse_html_table(table_el: Any) -> pd.DataFrame:
    """Parse an lxml <table> element into a clean DataFrame without requiring bs4."""
    headers: list[str] = []
    header_rows = table_el.xpath(".//thead//tr")
    if header_rows:
        cells = header_rows[-1].xpath("./th|./td")
        headers = [_clean_text("".join(c.itertext())) for c in cells]

    body_rows = table_el.xpath(".//tbody//tr")
    if not body_rows:
        body_rows = table_el.xpath(".//tr")
        if body_rows and not headers:
            cells = body_rows[0].xpath("./th|./td")
            headers = [_clean_text("".join(c.itertext())) for c in cells]
            body_rows = body_rows[1:]

    rows: list[list[str]] = []
    for tr in body_rows:
        cells = tr.xpath("./th|./td")
        if not cells:
            continue
        row = [_clean_text("".join(c.itertext())) for c in cells]
        if any(row):
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    max_cols = max(len(headers), max(len(r) for r in rows))
    if not headers:
        headers = ["Particulars"] + [f"Col_{i}" for i in range(1, max_cols)]
    else:
        if not headers[0]:
            headers[0] = "Particulars"
        while len(headers) < max_cols:
            headers.append(f"Col_{len(headers)}")

    padded_rows = [r + [""] * (max_cols - len(r)) for r in rows]
    df = pd.DataFrame(padded_rows, columns=headers[:max_cols])
    first_col = df.columns[0]
    df = df[df[first_col].astype(str).str.strip() != ""].reset_index(drop=True)
    return df


def _parse_top_ratios(doc: Any) -> dict[str, str]:
    ratios: dict[str, str] = {}
    for li in doc.xpath("//ul[@id='top-ratios']/li"):
        name_nodes = li.xpath(".//span[contains(@class,'name')]")
        val_nodes = li.xpath(".//span[contains(@class,'value')]")
        if not name_nodes or not val_nodes:
            continue
        key = _clean_text("".join(name_nodes[0].itertext()))
        raw_val = _clean_text("".join(val_nodes[0].itertext()))
        if key:
            ratios[key] = raw_val
    return ratios


def _extract_price(top_ratios: dict[str, str], html_text: str) -> float | None:
    for key, val in top_ratios.items():
        if "current price" in key.lower():
            num = _clean_number(val)
            if pd.notna(num) and num > 0:
                return float(num)
    for pat in (
        r"Current Price</span>\s*<span[^>]*>[^0-9]*([0-9,]+(?:\.[0-9]+)?)",
        r"current_price\s*[:=]\s*([0-9,]+(?:\.[0-9]+)?)",
    ):
        match = re.search(pat, html_text, re.I | re.S)
        if match:
            num = _clean_number(match.group(1))
            if pd.notna(num) and num > 0:
                return float(num)
    return None


def _table_to_long(table: pd.DataFrame, statement_name: str, limit: int | None = None) -> pd.DataFrame:
    """Convert Screener row-oriented table (Particulars x Period cols) to canonical long format."""
    if table is None or table.empty or table.shape[1] < 2:
        return pd.DataFrame()
    label_col = table.columns[0]
    period_cols: list[tuple[str, pd.Timestamp]] = []
    for col in table.columns[1:]:
        p = _period(col)
        if p is not None:
            period_cols.append((col, p))
    if not period_cols:
        return pd.DataFrame()

    # Keep the most recent `limit` reporting periods if specified.
    period_cols.sort(key=lambda item: item[1])
    if limit and limit > 0 and len(period_cols) > limit:
        period_cols = period_cols[-limit:]

    rows: list[dict[str, Any]] = []
    for _, record in table.iterrows():
        label = _clean_text(record[label_col])
        if not label:
            continue
        for col, period in period_cols:
            val = _clean_number(record[col])
            if pd.notna(val):
                rows.append({
                    "Period": period,
                    "Statement": statement_name,
                    "Line item": label,
                    "Value": float(val),
                    "Unit": "₹ crore",
                    "Concept": label,
                })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["Period"] = pd.to_datetime(frame["Period"], errors="coerce")
        frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce")
        frame = frame.dropna(subset=["Period", "Value"]).sort_values(["Period", "Line item"])
        frame = frame.drop_duplicates(["Period", "Statement", "Line item"], keep="last").reset_index(drop=True)
    return frame


def _trim_raw_table(table: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """Keep Particulars + the latest `limit` columns (plus TTM if present) for clean display."""
    if table is None or table.empty or not limit or table.shape[1] <= limit + 1:
        return table
    first_col = table.columns[0]
    other_cols = list(table.columns[1:])
    keep = other_cols[-limit:]
    return table[[first_col] + keep].copy()


def parse_screener_html(
    html_text: str,
    symbol: str,
    url: str = "",
    basis: str = "consolidated",
    frequency: str = "annual",
    limit: int | None = None,
) -> ScreenerResult:
    """Parse a Screener.in company HTML page into structured tables & canonical frames."""
    if not html_text or "Company not found" in html_text:
        raise ScreenerError(f"Screener.in has no company page for {symbol}.", 404)

    doc = lxml_html.fromstring(html_text)
    h1_nodes = doc.xpath("//h1")
    company_name = _clean_text("".join(h1_nodes[0].itertext())) if h1_nodes else symbol
    top_ratios = _parse_top_ratios(doc)
    price = _extract_price(top_ratios, html_text)

    # Extract sector / peer breadcrumb text if available (useful for banking/NBFC detection).
    peer_links = doc.xpath("//section[@id='peers']//p[contains(@class,'sub')]//a")
    sector_text = " / ".join(_clean_text("".join(a.itertext())) for a in peer_links if _clean_text("".join(a.itertext())))

    section_ids = ("quarters", "profit-loss", "balance-sheet", "cash-flow", "ratios")
    parsed_sections: dict[str, pd.DataFrame] = {}
    for sec_id in section_ids:
        tables = doc.xpath(f"//section[@id='{sec_id}']//table")
        if tables:
            df = _parse_html_table(tables[0])
            if not df.empty:
                parsed_sections[sec_id] = df

    freq = str(frequency or "annual").strip().lower()
    raw_tables: dict[str, pd.DataFrame] = {}
    normalized: dict[str, pd.DataFrame] = {}

    if freq == "quarterly":
        if "quarters" in parsed_sections:
            raw_tables["income"] = _trim_raw_table(parsed_sections["quarters"], limit)
            norm = _table_to_long(parsed_sections["quarters"], "Quarterly results", limit=limit)
            if not norm.empty:
                normalized["income"] = norm
    else:
        if "profit-loss" in parsed_sections:
            raw_tables["income"] = _trim_raw_table(parsed_sections["profit-loss"], limit)
            norm = _table_to_long(parsed_sections["profit-loss"], "Profit and loss", limit=limit)
            if not norm.empty:
                normalized["income"] = norm
        if "balance-sheet" in parsed_sections:
            raw_tables["balance"] = _trim_raw_table(parsed_sections["balance-sheet"], limit)
            norm = _table_to_long(parsed_sections["balance-sheet"], "Balance sheet", limit=limit)
            if not norm.empty:
                normalized["balance"] = norm
        if "cash-flow" in parsed_sections:
            raw_tables["cashflow"] = _trim_raw_table(parsed_sections["cash-flow"], limit)
            norm = _table_to_long(parsed_sections["cash-flow"], "Cash flow", limit=limit)
            if not norm.empty:
                normalized["cashflow"] = norm
        if "ratios" in parsed_sections:
            raw_tables["ratios"] = _trim_raw_table(parsed_sections["ratios"], limit)
            norm = _table_to_long(parsed_sections["ratios"], "Financial ratios", limit=limit)
            if not norm.empty:
                normalized["ratios"] = norm

    return ScreenerResult(
        symbol=symbol.upper(),
        company_name=company_name or symbol.upper(),
        url=url,
        basis=basis,
        top_ratios=top_ratios,
        price=price,
        sector_text=sector_text,
        raw_tables=raw_tables,
        normalized=normalized,
    )


class ScreenerClient:
    """HTTP client for Screener.in public company pages with search-API slug resolution."""

    def __init__(self, timeout: float = 15.0):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(_HEADERS)

    def search_company(self, query: str) -> list[dict[str, Any]]:
        clean = str(query or "").strip()
        if not clean:
            return []
        try:
            resp = self.session.get(
                f"{SCREENER_BASE}/api/company/search/",
                params={"q": clean},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return []
            payload = resp.json()
            if isinstance(payload, list):
                return [item for item in payload if isinstance(item, dict) and item.get("url")]
        except Exception:
            return []
        return []

    def _fetch_url(self, url: str) -> str | None:
        try:
            resp = self.session.get(url, timeout=self.timeout, allow_redirects=True)
        except requests.Timeout as exc:
            raise ScreenerError("Screener.in request timed out. Please retry.") from exc
        except requests.RequestException as exc:
            raise ScreenerError(f"Could not connect to Screener.in: {exc}") from exc

        if resp.status_code == 429:
            raise ScreenerError("Screener.in rate limit reached (HTTP 429). Wait briefly and retry.", 429)
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise ScreenerError(f"Screener.in returned HTTP {resp.status_code}.", resp.status_code)
        if "Company not found" in resp.text:
            return None
        return resp.text

    def fetch_company(
        self,
        query: str,
        frequency: str = "annual",
        basis: str = "consolidated",
        limit: int | None = None,
    ) -> ScreenerResult:
        clean = str(query or "").strip().upper().replace(".NS", "").replace(".BO", "")
        if not clean:
            raise ScreenerError("Symbol is empty.")

        basis_norm = "standalone" if str(basis).strip().lower() == "standalone" else "consolidated"
        candidate_paths: list[tuple[str, str]] = []

        if re.fullmatch(r"[A-Z0-9&._-]+", clean):
            if basis_norm == "consolidated":
                candidate_paths.append((f"/company/{clean}/consolidated/", "consolidated"))
                candidate_paths.append((f"/company/{clean}/", "standalone"))
            else:
                candidate_paths.append((f"/company/{clean}/", "standalone"))
                candidate_paths.append((f"/company/{clean}/consolidated/", "consolidated"))

        best_result: ScreenerResult | None = None
        for path, actual_basis in candidate_paths:
            url = f"{SCREENER_BASE}{path}"
            html_text = self._fetch_url(url)
            if not html_text:
                continue
            parsed = parse_screener_html(
                html_text, clean, url=url, basis=actual_basis, frequency=frequency, limit=limit
            )
            if parsed.normalized:
                return parsed
            best_result = best_result or parsed

        # Search API fallback (handles company names like "Infosys", "HDFC Bank", or alias tickers).
        matches = self.search_company(query)
        for match in matches[:2]:
            rel_url = str(match.get("url", "")).strip()
            if not rel_url.startswith("/company/"):
                continue
            slug_parts = [p for p in rel_url.split("/") if p]
            slug = slug_parts[1] if len(slug_parts) >= 2 else clean
            urls_to_try = (
                [(f"{SCREENER_BASE}/company/{slug}/consolidated/", "consolidated"),
                 (f"{SCREENER_BASE}/company/{slug}/", "standalone")]
                if basis_norm == "consolidated"
                else [(f"{SCREENER_BASE}/company/{slug}/", "standalone"),
                      (f"{SCREENER_BASE}/company/{slug}/consolidated/", "consolidated")]
            )
            for url, actual_basis in urls_to_try:
                html_text = self._fetch_url(url)
                if not html_text:
                    continue
                parsed = parse_screener_html(
                    html_text, slug, url=url, basis=actual_basis, frequency=frequency, limit=limit
                )
                if parsed.normalized:
                    return parsed
                best_result = best_result or parsed

        if best_result is not None:
            return best_result
        raise ScreenerError(f"Could not locate financial statements on Screener.in for '{query}'.", 404)
