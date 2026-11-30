# EquityLens — Equity Research Dashboard

A Python/Streamlit equity research dashboard designed for **Indian NSE/BSE listed companies** (and US/Global equities). It pulls market quotes, 1-year price history, and multi-year annual/quarterly financial statements across free-first data providers, normalises them into a unified analytical schema, and generates ratio trends, rule-based forensic alerts, an Isolation Forest anomaly screen, and an analyst triage view.

## Key Features

- **Exchange-aware symbol routing (`equitylens/symbols.py`):** Prevents Indian/US ticker collisions (e.g., `TCS` on NSE vs. US, `INFY.NS` vs. `INFY.BO`, or 6-digit BSE codes like `500209`).
- **Works out-of-the-box for Indian stocks with zero API keys:**
  - **Quotes & 1Y Price History:** Yahoo Finance (`.NS` → `.BO` automatic fallback) enriched with Screener.in valuation ratios (`Market Cap`, `P/E`, `ROCE`, `ROE`, `52W High/Low`).
  - **Financial Statements (₹ Crore):** Screener.in (`#profit-loss`, `#quarters`, `#balance-sheet`, `#cash-flow`, `#ratios`, consolidated → standalone automatic fallback) → Fincrux (24-hour cached to protect the 5 calls/day Hobby limit) → Yahoo Finance (`yfinance`, auto-scaled to ₹ Crore) → FMP → Finnhub → optional private local CMIE Prowess SQLite.
- **US / Global Equity Support:** Switch the sidebar Market selector to **US / Global** for Finnhub / FMP / Yahoo Finance routing (auto-scaled to USD Millions).
- **Analytics & Forensic Screening:**
  - Annual and quarterly YoY growth (4-quarter lag to avoid seasonality), operating & net margins, CFO/Net Income, Debt/Assets, Debt/Equity, Interest Coverage, Current Ratio, ROE, ROA, Receivables-vs-Revenue gap, and Free Cash Flow.
  - Automatic detection of Banks, NBFCs, and Insurers so non-financial leverage/EFRIS models are withheld with an explicit sector caveat.
  - Rule-based research alerts, Isolation Forest ML anomaly screen (requires $\ge 12$ complete periods), EFRIS 0–100 prototype signal, interactive Plotly charts, and one-click CSV exports.

## Data Provider Free-Tier Reality

| Provider | Free-Tier Coverage | Role in EquityLens |
| :--- | :--- | :--- |
| **Screener.in** | Public Indian NSE/BSE statements (~10Y Ind AS in ₹ Cr) + valuation ratios | Primary Indian statements + valuation highlights (no key needed) |
| **Yahoo Finance** | Live/delayed `.NS`/`.BO`/US quotes, 1Y OHLCV charts, 4–5Y statements (`yfinance`) | Primary Indian quotes/charts + universal statement backup (no key needed) |
| **Fincrux** | Indian NSE/BSE statements (Hobby plan: 5 calls/day) | Secondary Indian statements (only called when Screener misses; cached 24h) |
| **FMP (`/stable/`)** | US equities (250 calls/day); NSE/BSE fundamentals mostly require paid plans | Primary US statements + optional Indian fallback |
| **Finnhub** | US quotes/metrics; NSE/BSE & `/stock/financials` require paid/Enterprise plans | Primary US quotes + optional paid fallback |

## Run Locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

### Optional API Keys

Indian equities work without any API keys. To enable Fincrux, FMP, and Finnhub as secondary/global providers, create `.streamlit/secrets.toml` (never commit this file to Git):

```toml
FINCRUX_API_KEY = "your_fincrux_key"
FMP_API_KEY = "your_fmp_key"
FINNHUB_API_KEY = "your_finnhub_key"
```

## Run Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Deploy to Streamlit Community Cloud

See [`DEPLOY_GUIDE.md`](DEPLOY_GUIDE.md). Main entry point: `app.py`. Dependencies: `requirements.txt`.
