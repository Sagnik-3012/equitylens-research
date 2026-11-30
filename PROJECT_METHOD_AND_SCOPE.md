# EquityLens — Project method, stakeholder and scope

## 1. Primary stakeholder and decision

**Primary stakeholder:** an equity research analyst reviewing Indian listed non-financial companies.

**Decision supported:** which companies or financial developments warrant deeper research, and which operating, liquidity, leverage or earnings-quality signals should be investigated next.

EquityLens is a first-pass research and screening aid. It does not issue buy/sell recommendations or label a company fraudulent.

## 2. Product workflow

The analyst enters an NSE ticker, company name, ISIN or CUSIP in one search box and presses Analyse. EquityLens resolves the issuer, requests the latest quote/profile and (where the Finnhub plan allows it) annual/quarterly income statement, balance sheet and cash-flow information. It then shows a compact company page with the quote timestamp, selected financial metrics, historical trends, data source and research flags.

## 3. Data sources and lineage

| Data | Source | Role | Limitation |
|---|---|---|---|
| Symbol search and company identity | Finnhub `/search`, `/stock/profile2` | Resolve symbol/name/ISIN/CUSIP and display company profile | Exchange mapping and plan coverage vary |
| Market quote and key metrics | Finnhub `/quote`, `/stock/metric` | Primary market snapshot and valuation metrics | Plan/exchange entitlements apply; timestamp is shown |
| Financial statements | Finnhub `/stock/financials` | Annual/quarterly income statement, balance sheet and cash flow | Global fundamental access is plan-dependent; verify user account |
| Market quote and price history fallback | Yahoo Finance chart endpoint | Backup quote and daily price-history chart | Not a guaranteed real-time/institutional redistribution feed |
| Historical Infosys statements | User's CMIE Prowess DX export in local SQLite | Academic/Prowess fallback for Infosys | Kept private; cloud use requires CMIE permission |

Each visible data block should disclose its source and timestamp/period. Provider units are preserved rather than silently assumed to be INR crore.

## 4. Financial analysis methods

- Revenue and net-income growth.
- Quarterly YoY growth based on the same quarter one year earlier (period lag of four), reducing seasonality relative to QoQ comparisons.
- Net margin, operating income, operating cash flow/net income, debt/assets, current ratio, ROE and ROA when source inputs exist.
- Receivables growth relative to revenue growth as a working-capital research signal.
- Free cash flow only when CFO and capex inputs are present and their sign convention is usable.
- Annual/quarterly trend table and downloadable calculated metrics.

No missing input is converted to zero. Ratios are not calculated if the denominator is zero or absent. Banks, NBFCs and insurers are outside the initial non-financial model: EquityLens withholds its standard leverage/cash-conversion/EFRIS screens for those sectors until a separate model is developed.

## 5. Forensic screening and AI/ML contribution

1. **Transparent rule alerts:** weak cash conversion, high debt/assets, receivables growth materially exceeding revenue growth, and profit growth lagging positive sales growth. Each alert includes the observed metric and suggested follow-up.
2. **Isolation Forest anomaly screen:** multivariate, unsupervised outlier screening on the issuer's own history. The model is run only when at least 12 complete periods are available. An unusual period is a prompt for analyst review, not evidence of fraud.
3. **EquityLens Fundamental Resilience & Integrity Signal (EFRIS):** experimental 0–100 prototype. It equally averages available 0–25 components: (i) revenue/net-income growth direction, (ii) CFO/net income bands, (iii) debt/assets bands, and (iv) net-margin trend. Missing components are excluded; at least two components are required. The signal is not sector-adjusted, statistically calibrated or externally validated. It is included as a transparent prototype metric for the academic project, not a rating or investment recommendation.

Beneish M-Score, Dechow F-Score, Altman Z-Score and Benford's Law are not forced into the MVP. They require complete, context-appropriate input sets, correct model variants and (for Benford) suitable transaction-level populations. They should be added only after validating coverage and suitability for the selected company universe.

## 6. How this addresses the course/WAI project brief

- **Real data:** public market and standardized corporate financial data through provider APIs, plus the user's actual Prowess history for Infosys where licensing permits.
- **Financial statement analysis:** income statement, balance sheet and cash-flow indicators, profitability, growth, liquidity, leverage and cash conversion.
- **Forensic accounting:** red-flag screening, financial trend inconsistencies and multivariate anomaly screening.
- **AI/analytics:** Isolation Forest plus reproducible rule-based diagnostics and a transparent original prototype signal.
- **Dashboard:** one analyst-facing search and company research screen with source/time/period information.
- **Verification:** raw provider line items can be inspected and calculated metrics can be downloaded as CSV; code and tests are in the repository.

The course outline and WAI brief state different report-length ranges (course package: 10–12 pages; WAI brief: 11–15 pages). Confirm which instruction the instructor wants applied. A full submission should also include a prompt logbook, 8–10 slide presentation, 3-minute video, and organised code/data repository if those remain in the final course instructions.

## 7. Limitations and validation plan

- Finnhub account entitlement for NSE/global fundamentals must be tested with the user's actual API key; a 403 is reported, not bypassed.
- Finnhub's Enterprise pricing page lists global standardized fundamentals and redistribution rights. Personal-use plans must not be assumed to allow other viewers or public distribution.
- Yahoo fallback quote timestamp may be delayed or the last available close; it is not labelled live without a recent provider timestamp.
- CMIE Prowess data must not be uploaded to a public repository or hosted service without permission under the user's institutional licence.
- EFRIS thresholds and Isolation Forest outputs require sector/industry-specific validation and analyst review.
- No generative-AI narrative assistant or automated filing/annual-report extraction is claimed in this version.
