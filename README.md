# EquityLens — Equity Research & Quality Intelligence Dashboard

A Python/Streamlit equity research dashboard built for **Indian NSE/BSE listed companies** (and US/Global equities). Beyond standard ratio tables, EquityLens implements two proprietary cross-statement analytical frameworks—**EFQRS** and **EFSD**—to help analysts assess how reliably a company converts growth, accounting profits, and capital into sustainable financial strength.

## Proprietary Analytical Frameworks

### 1. EFQRS — EquityLens Financial Quality & Resilience Score (0–100)
$$\text{EFQRS} = 0.25\,\text{GQ} + 0.25\,\text{ECI} + 0.20\,\text{BSR} + 0.15\,\text{CER} + 0.15\,\text{OC}$$

- **Growth Quality (GQ — 25%):** Evaluates YoY Revenue, Operating Profit, Net Income, and CFO growth with an explicit divergence penalty $D_g = \max(0, g_{\text{Revenue}} - g_{\text{CFO}})$ and standardized coherence adjustment.
- **Earnings-to-Cash Integrity (ECI — 25%):** Anchored on multi-period cumulative cash conversion ($\sum \text{CFO} / \sum \text{Net Income}$ over 3–5 years) alongside latest CFO/NI, CFO/Revenue, and FCF/Net Income.
- **Balance Sheet Stress Resistance (BSR — 20%):** Combines Debt/Assets, Debt/Equity, Interest Coverage, Current Ratio, Cash/Debt cushion, and leverage evolution $\Delta L = (\text{Debt}_t - \text{Debt}_{t-1})/\text{Debt}_{t-1}$ with debt-free guardrails.
- **Capital Efficiency & Retention (CER — 15%):** Combines ROE, ROA, Reserves growth, asset-vs-earnings growth coherence, and guarded incremental earnings-to-assets ($\Delta \text{Net Income} / \Delta \text{Assets}$).
- **Operating Consistency (OC — 15%):** Scores multi-period stability via $1 / (1 + \sigma)$ across Operating Margin, Net Margin, Revenue Growth, CFO/Revenue, and Debt/Assets.

### 2. EFSD — EquityLens Financial Signal Divergence (0–100 + Historical Z-Scores)
$$\text{EFSD} = \sum_{i=1}^{4} w_i D_i$$

Presented **separately alongside EFQRS** (never merged into one number). Measures internal inconsistency across Income Statement, Cash Flow, and Balance Sheet using four equal-weighted signals:
1. **Growth–Cash Divergence ($D_1$)**
2. **Profit–Cash Divergence ($D_2$)**
3. **Asset–Earnings Divergence ($D_3$)**
4. **Debt–Performance Divergence ($D_4$)**

### 3. Directional Trajectories & Deterioration Event Monitor ($Y_t$)
- **Trajectories:** Classifies **Growth**, **Cash Conversion**, **Leverage**, and **Operating Margin** as `Improving`, `Stable`, or `Weakening`.
- **Financial Deterioration Event Monitor:** Tracks the 5 rule-based deterioration conditions across the issuer's reported history (`Y_t = 1` when $\ge 2$ conditions trigger). Supervised ML deterioration probabilities are intentionally withheld until trained and calibrated on a multi-company point-in-time panel dataset (Phase 2).
- **Sector Guardrail:** Banks, NBFCs, and Insurers are detected automatically and non-financial EFQRS/EFSD/forensic models are withheld with an explicit sector caveat.

## Data Providers (Free-First)

- **Indian Stocks (NSE/BSE — zero API keys needed):** Yahoo Finance (`.NS`/`.BO` quotes & 1Y charts) + Screener.in (Ind AS statements in ₹ Crore & valuation ratios) → Fincrux (24h cached backup) → Yahoo Finance (`yfinance`, scaled to ₹ Crore) → FMP → Finnhub → optional local CMIE Prowess SQLite.
- **US / Global Stocks:** Finnhub / FMP / Yahoo Finance (scaled to USD Millions).

## Run Locally & Test

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
