# Deploy EquityLens to GitHub & Streamlit Community Cloud

## Before Publishing

- **Never commit `.streamlit/secrets.toml`** or any real API keys to GitHub. The included `.gitignore` already excludes `.streamlit/secrets.toml` and `private_data/`.
- Indian stocks work immediately via **Screener.in** and **Yahoo Finance** even if you leave Secrets empty. Adding `FINCRUX_API_KEY`, `FMP_API_KEY`, and `FINNHUB_API_KEY` enables the backup and US/Global tiers.

## 1. Push to GitHub

Using **GitHub Desktop** (or Git CLI):

1. Extract this ZIP and copy all project files (`app.py`, `requirements.txt`, `requirements-dev.txt`, `equitylens/`, `tests/`, `.streamlit/`, `.github/`, `.gitignore`, docs) into your local repository folder.
2. Verify `.streamlit/secrets.toml` is **not** staged.
3. Commit and push to `main`:
   ```bash
   git add .
   git commit -m "Fix Indian equity providers (Screener, Fincrux, Yahoo) and dashboard pipeline"
   git push origin main
   ```
4. Check the **Actions** tab on GitHub — the included `.github/workflows/tests.yml` workflow will automatically run `pytest` on Python 3.12.

## 2. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io/ and click **Create app**.
2. Select your GitHub repository, branch `main`, and main file path `app.py`.
3. Under **Advanced settings**, choose Python `3.12`.
4. Paste your optional API keys into **Secrets**:

   ```toml
   FINCRUX_API_KEY = "your_fincrux_api_key"
   FMP_API_KEY = "your_fmp_api_key"
   FINNHUB_API_KEY = "your_finnhub_api_key"
   ```

5. Click **Save** and **Deploy**.

## 3. Troubleshooting

- **Fincrux HTTP 429:** The free Hobby plan allows 5 calls/day. EquityLens caches statement fetches for 24 hours and only calls Fincrux if Screener.in cannot supply a statement.
- **FMP HTTP 402/403 or Finnhub HTTP 403 on Indian stocks:** Expected on free plans for NSE/BSE symbols. EquityLens logs this in the **Diagnostics & Lineage** tab and serves Indian data cleanly from Screener.in and Yahoo Finance.
- **Standalone-only Indian companies:** If a company does not publish consolidated statements, both Screener.in and Fincrux automatically fall back to standalone statements.
