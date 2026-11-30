"""Symbol normalization and exchange routing for Indian (NSE/BSE) and global equities."""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ResolvedSymbol:
    raw: str
    base: str
    market: str  # "india" or "global"
    exchange: str  # "NS", "BO", or ""
    yahoo_candidates: tuple[str, ...]
    screener_symbol: str
    fincrux_symbol: str
    fmp_symbol: str
    finnhub_symbol: str


def parse_symbol(raw_input: str, market: str = "india") -> ResolvedSymbol:
    """Resolve user input into provider-specific symbols without cross-market collisions.

    Examples:
      parse_symbol("TCS", market="india")
          -> yahoo=("TCS.NS", "TCS.BO"), fmp="TCS.NS", finnhub="TCS.NS", screener="TCS"
      parse_symbol("INFY.BO", market="india")
          -> yahoo=("INFY.BO", "INFY.NS"), fmp="INFY.BO", finnhub="INFY.BO", screener="INFY"
      parse_symbol("NSE:RELIANCE", market="global")
          -> automatically routed to market="india", yahoo=("RELIANCE.NS", "RELIANCE.BO")
      parse_symbol("500209", market="india")
          -> 6-digit BSE scrip code -> yahoo=("500209.BO",), screener="500209"
      parse_symbol("AAPL", market="global")
          -> yahoo=("AAPL",), fmp="AAPL", finnhub="AAPL"
    """
    cleaned = str(raw_input or "").strip()
    upper = cleaned.upper()
    market_norm = str(market or "india").strip().lower()
    if market_norm not in {"india", "global"}:
        market_norm = "india"

    exchange = ""
    base = upper

    if upper.startswith("NSE:"):
        base = upper.split(":", 1)[1].strip()
        exchange = "NS"
        market_norm = "india"
    elif upper.startswith("BSE:"):
        base = upper.split(":", 1)[1].strip()
        exchange = "BO"
        market_norm = "india"
    elif upper.endswith(".NS"):
        base = upper[:-3].strip()
        exchange = "NS"
        market_norm = "india"
    elif upper.endswith(".BO"):
        base = upper[:-3].strip()
        exchange = "BO"
        market_norm = "india"
    elif re.fullmatch(r"\d{6}", upper):
        exchange = "BO"
        market_norm = "india"

    if market_norm == "india":
        if exchange == "BO":
            yahoo_candidates = (f"{base}.BO",) if re.fullmatch(r"\d{6}", base) else (f"{base}.BO", f"{base}.NS")
            preferred_suffix = "BO"
        else:
            yahoo_candidates = (f"{base}.NS", f"{base}.BO")
            preferred_suffix = "NS"
        fmp_symbol = f"{base}.{preferred_suffix}"
        finnhub_symbol = f"{base}.{preferred_suffix}"
        return ResolvedSymbol(
            raw=cleaned,
            base=base,
            market="india",
            exchange=preferred_suffix,
            yahoo_candidates=yahoo_candidates,
            screener_symbol=base,
            fincrux_symbol=base,
            fmp_symbol=fmp_symbol,
            finnhub_symbol=finnhub_symbol,
        )

    return ResolvedSymbol(
        raw=cleaned,
        base=base,
        market="global",
        exchange="",
        yahoo_candidates=(base,),
        screener_symbol="",
        fincrux_symbol="",
        fmp_symbol=base,
        finnhub_symbol=base,
    )
