"""Unit tests for Indian equity routing, Screener parsing, Fincrux fallback, Yahoo scaling & pipeline."""
from __future__ import annotations

import pandas as pd
import pytest

from equitylens.analysis import calculate_metrics, canonicalize, is_financial_sector
from equitylens.fincrux import FincruxClient, FincruxError, extract_fincrux_quote
from equitylens.fmp import FMPClient, FMPError, normalize_fmp_records
from equitylens.pipeline import fetch_statements_and_analyze
from equitylens.screener import ScreenerClient, parse_screener_html
from equitylens.symbols import parse_symbol
from equitylens.yahoo import normalize_yahoo_table


SAMPLE_SCREENER_HTML = """
<html>
<body>
  <h1>Infosys Ltd</h1>
  <ul id="top-ratios">
    <li><span class="name">Market Cap</span><span class="value">₹ 7,45,000 Cr.</span></li>
    <li><span class="name">Current Price</span><span class="value">₹ 1,812</span></li>
    <li><span class="name">Stock P/E</span><span class="value">28.4</span></li>
    <li><span class="name">ROCE</span><span class="value">39.5 %</span></li>
    <li><span class="name">ROE</span><span class="value">31.8 %</span></li>
  </ul>
  <section id="peers">
    <p class="sub"><a href="/market/IN09/">Information Technology</a> <a href="/market/IN09/IN0901/">Computers - Software</a></p>
  </section>
  <section id="quarters">
    <table>
      <thead><tr><th></th><th>Dec 2023</th><th>Mar 2024</th><th>Jun 2024</th><th>Sep 2024</th><th>Dec 2024</th></tr></thead>
      <tbody>
        <tr><td>Sales +</td><td>38,821</td><td>37,923</td><td>39,315</td><td>40,986</td><td>41,764</td></tr>
        <tr><td>Expenses +</td><td>29,680</td><td>29,100</td><td>29,900</td><td>31,000</td><td>31,500</td></tr>
        <tr><td>Operating Profit</td><td>9,141</td><td>8,823</td><td>9,415</td><td>9,986</td><td>10,264</td></tr>
        <tr><td>OPM %</td><td>24%</td><td>23%</td><td>24%</td><td>24%</td><td>25%</td></tr>
        <tr><td>Net Profit +</td><td>6,113</td><td>7,975</td><td>6,374</td><td>6,516</td><td>6,822</td></tr>
      </tbody>
    </table>
  </section>
  <section id="profit-loss">
    <table>
      <thead><tr><th></th><th>Mar 2023</th><th>Mar 2024</th><th>Mar 2025</th><th>TTM</th></tr></thead>
      <tbody>
        <tr><td>Sales +</td><td>1,46,767</td><td>1,53,670</td><td>1,62,990</td><td>1,62,990</td></tr>
        <tr><td>Expenses +</td><td>1,11,637</td><td>1,17,245</td><td>1,23,400</td><td>1,23,400</td></tr>
        <tr><td>Operating Profit</td><td>35,130</td><td>36,425</td><td>39,590</td><td>39,590</td></tr>
        <tr><td>OPM %</td><td>24%</td><td>24%</td><td>24%</td><td>24%</td></tr>
        <tr><td>Interest</td><td>284</td><td>470</td><td>420</td><td>420</td></tr>
        <tr><td>Profit before tax</td><td>33,322</td><td>35,988</td><td>37,600</td><td>37,600</td></tr>
        <tr><td>Net Profit +</td><td>24,108</td><td>26,248</td><td>26,750</td><td>26,750</td></tr>
      </tbody>
    </table>
  </section>
  <section id="balance-sheet">
    <table>
      <thead><tr><th></th><th>Mar 2023</th><th>Mar 2024</th><th>Mar 2025</th></tr></thead>
      <tbody>
        <tr><td>Equity Capital</td><td>2,069</td><td>2,071</td><td>2,072</td></tr>
        <tr><td>Reserves</td><td>73,338</td><td>86,045</td><td>93,746</td></tr>
        <tr><td>Borrowings +</td><td>8,299</td><td>8,359</td><td>8,227</td></tr>
        <tr><td>Total Assets</td><td>1,25,816</td><td>1,37,814</td><td>1,48,903</td></tr>
      </tbody>
    </table>
  </section>
  <section id="cash-flow">
    <table>
      <thead><tr><th></th><th>Mar 2023</th><th>Mar 2024</th><th>Mar 2025</th></tr></thead>
      <tbody>
        <tr><td>Cash from Operating Activity +</td><td>22,467</td><td>25,210</td><td>35,694</td></tr>
        <tr><td>Cash from Investing Activity +</td><td>-1,209</td><td>-5,009</td><td>-6,120</td></tr>
        <tr><td>Cash from Financing Activity +</td><td>-26,695</td><td>-17,504</td><td>-21,450</td></tr>
      </tbody>
    </table>
  </section>
</body>
</html>
"""


def test_symbol_routing_prevents_india_us_collisions():
    tcs_in = parse_symbol("TCS", market="india")
    assert tcs_in.market == "india"
    assert tcs_in.yahoo_candidates == ("TCS.NS", "TCS.BO")
    assert tcs_in.fmp_symbol == "TCS.NS"
    assert tcs_in.finnhub_symbol == "TCS.NS"
    assert tcs_in.screener_symbol == "TCS"

    bse_code = parse_symbol("500209", market="india")
    assert bse_code.exchange == "BO"
    assert bse_code.yahoo_candidates == ("500209.BO",)

    nse_explicit = parse_symbol("NSE:RELIANCE", market="global")
    assert nse_explicit.market == "india"
    assert nse_explicit.base == "RELIANCE"
    assert nse_explicit.yahoo_candidates == ("RELIANCE.NS", "RELIANCE.BO")

    us_stock = parse_symbol("AAPL", market="global")
    assert us_stock.market == "global"
    assert us_stock.yahoo_candidates == ("AAPL",)
    assert us_stock.fmp_symbol == "AAPL"


def test_screener_html_parses_annual_and_quarterly_separately_and_strips_plus():
    annual = parse_screener_html(SAMPLE_SCREENER_HTML, "INFY", frequency="annual")
    assert annual.company_name == "Infosys Ltd"
    assert annual.price == 1812.0
    assert annual.top_ratios["Stock P/E"] == "28.4"
    assert set(["income", "balance", "cashflow"]).issubset(annual.normalized)

    canonical = canonicalize(annual.normalized)
    metrics = calculate_metrics(canonical, frequency="annual")
    latest = metrics.iloc[-1]
    assert latest["Revenue"] == 162990.0
    assert latest["Net income"] == 26750.0
    assert latest["Total equity"] == 95818.0
    assert latest["Total debt"] == 8227.0
    assert latest["Operating cash flow"] == 35694.0
    assert round(latest["CFO / Net income"], 2) == round(35694.0 / 26750.0, 2)

    quarterly = parse_screener_html(SAMPLE_SCREENER_HTML, "INFY", frequency="quarterly")
    assert "income" in quarterly.normalized
    assert "balance" not in quarterly.normalized
    q_metrics = calculate_metrics(canonicalize(quarterly.normalized), frequency="quarterly")
    assert q_metrics.iloc[-1]["Revenue"] == 41764.0
    assert round(q_metrics.iloc[-1]["Revenue growth %"], 2) == round((41764.0 / 38821.0 - 1) * 100, 2)


def test_fincrux_consolidated_404_falls_back_to_standalone(monkeypatch):
    calls = []

    def fake_financials(self, symbol, statement_type="consolidated", force_update=False):
        calls.append((symbol, statement_type))
        if statement_type == "consolidated":
            raise FincruxError("Not found", status_code=404)
        return {
            "success": True,
            "data": {
                "top_ratios": {"Current Price": "₹ 425.50", "Market Cap": "₹ 12,000 Cr"},
                "profit_and_loss": [{"Category": "Sales +", "Mar 2025": 500}],
            },
        }

    monkeypatch.setattr(FincruxClient, "company_financials", fake_financials)
    client = FincruxClient("dummy-key")
    payload, resolved_sym, actual_basis = client.company_financials_with_fallback("SOLOIND", "consolidated")
    assert calls == [("SOLOIND", "consolidated"), ("SOLOIND", "standalone")]
    assert resolved_sym == "SOLOIND"
    assert actual_basis == "standalone"
    quote, ratios = extract_fincrux_quote(payload, symbol=resolved_sym)
    assert quote is not None and quote["price"] == 425.5
    assert ratios["Market Cap"] == "₹ 12,000 Cr"


def test_yahoo_table_scales_inr_to_crores_and_keeps_eps_unscaled():
    df = pd.DataFrame(
        {
            pd.Timestamp("2024-03-31"): [1_000_000_000_000.0, 150_000_000_000.0, 36.5],
            pd.Timestamp("2025-03-31"): [1_200_000_000_000.0, 200_000_000_000.0, 48.2],
        },
        index=["Total Revenue", "Net Income", "Basic EPS"],
    )
    disp, long_df = normalize_yahoo_table(df, "Income statement", currency="INR", limit=5)
    assert not disp.empty
    canon = canonicalize({"income": long_df})
    assert canon.iloc[-1]["Revenue"] == 120000.0  # 1.2e12 / 1e7 = 120,000 Cr
    assert canon.iloc[-1]["Net income"] == 20000.0
    assert canon.iloc[-1]["EPS"] == 48.2  # EPS remains unscaled


def test_fmp_402_gives_clear_free_tier_message_and_quarter_period(monkeypatch):
    class FakeResp:
        def __init__(self, status_code, text=""):
            self.status_code = status_code
            self.text = text

        def json(self):
            return []

    captured = {}

    def fake_get(self, url, params=None, timeout=None):
        captured["params"] = params
        return FakeResp(402, "Premium endpoint")

    monkeypatch.setattr("requests.Session.get", fake_get)
    client = FMPClient("dummy-fmp-key")
    with pytest.raises(FMPError, match="free FMP plan"):
        client.statement("TCS.NS", "income", frequency="quarterly", limit=4)
    assert captured["params"]["period"] == "quarter"

    norm = normalize_fmp_records(
        [{"date": "2025-03-31", "reportedCurrency": "INR", "revenue": 1_000_000_000_000, "netIncome": 100_000_000_000}],
        "income",
    )
    assert norm.loc[norm["Line item"] == "Revenue", "Value"].iloc[0] == 100000.0


def test_pipeline_runs_end_to_end_on_screener_without_any_api_keys(monkeypatch):
    parsed = parse_screener_html(SAMPLE_SCREENER_HTML, "INFY", url="https://www.screener.in/company/INFY/consolidated/", frequency="annual")
    monkeypatch.setattr(ScreenerClient, "fetch_company", lambda self, *a, **k: parsed)

    bundle = fetch_statements_and_analyze("INFY", market="india", frequency="annual", basis="consolidated", keys={})
    assert bundle.company_name == "Infosys Ltd"
    assert not bundle.is_financial
    assert bundle.sources["income"].startswith("Screener.in")
    assert not bundle.metrics.empty
    assert bundle.metrics.iloc[-1]["Revenue"] == 162990.0
    assert bundle.signal["score"] is not None
    assert bundle.analysis["headline"].startswith("Infosys Ltd")


def test_financial_sector_detection_flags_banks():
    assert is_financial_sector(company_name="HDFC Bank Ltd", sector_text="Banks / Private Sector Bank")
    assert not is_financial_sector(company_name="Infosys Ltd", sector_text="Information Technology")
