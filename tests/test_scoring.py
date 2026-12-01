"""Unit tests for EFQRS, EFSD, directional trajectories, and deterioration event monitoring."""
from __future__ import annotations

import pandas as pd

from equitylens.analysis import build_research_analysis, calculate_metrics
from equitylens.scoring import (
    compute_efqrs,
    compute_efsd,
    compute_trajectories,
    evaluate_deterioration_signals,
)


def _high_quality_company() -> pd.DataFrame:
    """Steady, debt-light compounder with strong cash backing across 5 annual periods."""
    return pd.DataFrame({
        "Period": pd.to_datetime(["2021-03-31", "2022-03-31", "2023-03-31", "2024-03-31", "2025-03-31"]),
        "Revenue": [10000.0, 11400.0, 13000.0, 14800.0, 16900.0],
        "Operating income": [2400.0, 2760.0, 3180.0, 3650.0, 4225.0],
        "Operating margin %": [24.0, 24.2, 24.5, 24.7, 25.0],
        "Finance costs": [50.0, 50.0, 48.0, 45.0, 42.0],
        "Net income": [1800.0, 2080.0, 2400.0, 2760.0, 3200.0],
        "Operating cash flow": [2050.0, 2320.0, 2700.0, 3100.0, 3650.0],
        "Capital expenditure": [-300.0, -350.0, -380.0, -420.0, -450.0],
        "Total assets": [11000.0, 12100.0, 13300.0, 14700.0, 16200.0],
        "Total equity": [8000.0, 9000.0, 10200.0, 11500.0, 13000.0],
        "Reserves": [7500.0, 8500.0, 9700.0, 11000.0, 12500.0],
        "Total debt": [200.0, 190.0, 180.0, 170.0, 160.0],
        "Current assets": [5000.0, 5600.0, 6200.0, 6900.0, 7700.0],
        "Current liabilities": [2200.0, 2400.0, 2600.0, 2850.0, 3100.0],
        "Cash": [2500.0, 2900.0, 3400.0, 3900.0, 4600.0],
        "Receivables": [1400.0, 1580.0, 1780.0, 2000.0, 2240.0],
    })


def _diverging_stressed_company() -> pd.DataFrame:
    """Company with headline revenue/profit growth contradicted by falling CFO, surging debt & receivables."""
    return pd.DataFrame({
        "Period": pd.to_datetime(["2021-03-31", "2022-03-31", "2023-03-31", "2024-03-31", "2025-03-31"]),
        "Revenue": [1000.0, 1180.0, 1400.0, 1680.0, 2050.0],
        "Operating income": [180.0, 200.0, 210.0, 220.0, 190.0],
        "Operating margin %": [18.0, 16.9, 15.0, 13.1, 9.3],
        "Finance costs": [30.0, 45.0, 65.0, 95.0, 135.0],
        "Net income": [110.0, 125.0, 135.0, 145.0, 150.0],
        "Operating cash flow": [105.0, 90.0, 70.0, 45.0, 20.0],
        "Capital expenditure": [-120.0, -150.0, -180.0, -210.0, -240.0],
        "Total assets": [1200.0, 1500.0, 1950.0, 2550.0, 3400.0],
        "Total equity": [600.0, 660.0, 720.0, 780.0, 820.0],
        "Reserves": [500.0, 560.0, 620.0, 680.0, 720.0],
        "Total debt": [300.0, 520.0, 820.0, 1250.0, 1900.0],
        "Current assets": [500.0, 620.0, 780.0, 980.0, 1250.0],
        "Current liabilities": [420.0, 580.0, 800.0, 1100.0, 1500.0],
        "Cash": [120.0, 100.0, 85.0, 70.0, 55.0],
        "Receivables": [180.0, 250.0, 360.0, 540.0, 840.0],
    })


def test_efqrs_distinguishes_strong_compounder_from_stressed_diverging_firm():
    strong_m = calculate_metrics(_high_quality_company(), frequency="annual")
    weak_m = calculate_metrics(_diverging_stressed_company(), frequency="annual")

    strong_efqrs = compute_efqrs(strong_m, frequency="annual")
    weak_efqrs = compute_efqrs(weak_m, frequency="annual")

    assert strong_efqrs["score"] is not None and strong_efqrs["score"] >= 80.0
    assert strong_efqrs["band"] == "Strong financial quality and resilience"
    assert strong_efqrs["coverage_pct"] == 100.0
    assert len(strong_efqrs["components"]) == 5

    assert weak_efqrs["score"] is not None and weak_efqrs["score"] < 45.0
    assert strong_efqrs["score"] > weak_efqrs["score"] + 40.0

    # Verify Growth Quality penalized Revenue-vs-CFO divergence D_g
    weak_gq = next(c for c in weak_efqrs["components"] if c["key"] == "GQ")
    assert weak_gq["submetrics"]["Divergence Penalty D_g (pp)"] > 50.0
    assert weak_gq["submetrics"]["Coherence Penalty Applied"] > 15.0

    # Verify Cumulative multi-period ECI was computed
    strong_eci = next(c for c in strong_efqrs["components"] if c["key"] == "ECI")
    assert any("Cumulative CFO/NI" in k for k in strong_eci["submetrics"])


def test_efsd_detects_cross_statement_inconsistency_and_computes_z_scores():
    strong_m = calculate_metrics(_high_quality_company(), frequency="annual")
    weak_m = calculate_metrics(_diverging_stressed_company(), frequency="annual")

    strong_efsd = compute_efsd(strong_m, frequency="annual")
    weak_efsd = compute_efsd(weak_m, frequency="annual")

    assert strong_efsd["score"] is not None and strong_efsd["score"] < 25.0
    assert weak_efsd["score"] is not None and weak_efsd["score"] >= 60.0
    assert weak_efsd["score"] > strong_efsd["score"] + 40.0
    assert len(weak_efsd["signals"]) == 4

    # All four divergence dimensions should flag elevated/high on the stressed firm
    for sig in weak_efsd["signals"]:
        assert sig["score"] is not None and sig["score"] >= 45.0


def test_cer_growth_guardrail_skips_tiny_or_negative_asset_changes():
    df = pd.DataFrame({
        "Period": pd.to_datetime(["2023-03-31", "2024-03-31", "2025-03-31"]),
        "Revenue": [1000.0, 1050.0, 1100.0],
        "Net income": [100.0, 110.0, 125.0],
        "Total assets": [2000.0, 2005.0, 2010.0],  # +0.25% asset change -> below 2% guardrail
        "Total equity": [1000.0, 1050.0, 1120.0],
    })
    metrics = calculate_metrics(df, frequency="annual")
    assert pd.isna(metrics.iloc[-1]["Incremental NI / Incremental Assets"])
    efqrs = compute_efqrs(metrics, frequency="annual")
    cer = next(c for c in efqrs["components"] if c["key"] == "CER")
    assert "Guarded" in str(cer["submetrics"]["Incremental ΔNI / ΔAssets"])


def test_trajectories_and_deterioration_event_triggers():
    strong_m = calculate_metrics(_high_quality_company(), frequency="annual")
    weak_m = calculate_metrics(_diverging_stressed_company(), frequency="annual")

    strong_traj = compute_trajectories(strong_m, frequency="annual")
    weak_traj = compute_trajectories(weak_m, frequency="annual")

    assert strong_traj["Leverage"]["direction"] in {"Improving", "Stable"}
    assert weak_traj["Leverage"]["direction"] == "Weakening"
    assert weak_traj["Operating Margin"]["direction"] == "Weakening"
    assert weak_traj["Cash Conversion"]["direction"] == "Weakening"

    strong_det = evaluate_deterioration_signals(strong_m, frequency="annual")
    weak_det = evaluate_deterioration_signals(weak_m, frequency="annual")

    assert strong_det["trigger_count"] == 0
    assert weak_det["trigger_count"] >= 3
    assert weak_det["watchlist_tier"] == "Elevated deterioration signals"
    assert weak_det["historical_events"].iloc[-1]["Deterioration Event (Y_t)"] == 1

    # Verify analyst report weaves EFQRS + EFSD seamlessly
    report = build_research_analysis(
        weak_m,
        company_name="Stressed Corp",
        efqrs=compute_efqrs(weak_m),
        efsd=compute_efsd(weak_m),
        trajectories=weak_traj,
    )
    assert report["stance"] == "Cautious research stance"
    assert any("EFSD" in c for c in report["concerns"])


def test_screener_interim_half_year_balance_sheet_does_not_break_annual_metrics():
    """Regression test: Screener appends Sep interim Balance Sheet onto Mar annual tables."""
    from equitylens.analysis import canonicalize
    from equitylens.screener import parse_screener_html

    html = """
    <html><body>
      <h1>Reliance Industries Ltd</h1>
      <section id="profit-loss"><table>
        <thead><tr><th></th><th>Mar 2023</th><th>Mar 2024</th><th>Mar 2025</th><th>Mar 2026</th><th>TTM</th></tr></thead>
        <tbody>
          <tr><td>Sales +</td><td>8,77,835</td><td>9,01,064</td><td>9,64,693</td><td>10,20,000</td><td>10,50,000</td></tr>
          <tr><td>Expenses +</td><td>7,35,000</td><td>7,38,000</td><td>7,90,000</td><td>8,30,000</td><td>8,55,000</td></tr>
          <tr><td>Operating Profit</td><td>1,42,835</td><td>1,63,064</td><td>1,74,693</td><td>1,90,000</td><td>1,95,000</td></tr>
          <tr><td>OPM %</td><td>16%</td><td>18%</td><td>18%</td><td>19%</td><td>19%</td></tr>
          <tr><td>Interest</td><td>19,571</td><td>23,118</td><td>24,269</td><td>25,000</td><td>25,500</td></tr>
          <tr><td>Net Profit +</td><td>74,088</td><td>79,020</td><td>81,309</td><td>88,500</td><td>91,000</td></tr>
        </tbody>
      </table></section>
      <section id="balance-sheet"><table>
        <thead><tr><th></th><th>Mar 2023</th><th>Mar 2024</th><th>Mar 2025</th><th>Mar 2026</th><th>Sep 2026</th></tr></thead>
        <tbody>
          <tr><td>Equity Capital</td><td>6,766</td><td>6,766</td><td>13,532</td><td>13,532</td><td>13,532</td></tr>
          <tr><td>Reserves</td><td>7,09,106</td><td>7,86,715</td><td>8,29,668</td><td>8,95,000</td><td>9,30,000</td></tr>
          <tr><td>Borrowings +</td><td>3,34,392</td><td>3,46,142</td><td>3,69,575</td><td>3,70,000</td><td>3,65,000</td></tr>
          <tr><td>Total Assets</td><td>16,07,431</td><td>17,55,986</td><td>19,50,121</td><td>20,00,000</td><td>20,50,000</td></tr>
        </tbody>
      </table></section>
      <section id="cash-flow"><table>
        <thead><tr><th></th><th>Mar 2023</th><th>Mar 2024</th><th>Mar 2025</th><th>Mar 2026</th></tr></thead>
        <tbody>
          <tr><td>Cash from Operating Activity +</td><td>1,15,032</td><td>1,58,788</td><td>1,78,703</td><td>1,92,000</td></tr>
        </tbody>
      </table></section>
      <section id="ratios"><table>
        <thead><tr><th></th><th>Mar 2023</th><th>Mar 2024</th><th>Mar 2025</th><th>Mar 2026</th></tr></thead>
        <tbody>
          <tr><td>Debtor Days</td><td>12</td><td>13</td><td>14</td><td>14</td></tr>
          <tr><td>ROCE %</td><td>9%</td><td>10%</td><td>10%</td><td>11%</td></tr>
        </tbody>
      </table></section>
    </body></html>
    """
    parsed = parse_screener_html(html, "RELIANCE", frequency="annual")
    canon = canonicalize(parsed.normalized, frequency="annual")
    # Sep 2026 interim-only BS row must be excluded from annual alignment
    assert pd.to_datetime(canon["Period"].iloc[-1]).strftime("%Y-%m-%d") == "2026-03-31"
    # Debtor Days -> implied Receivables must be derived automatically
    assert pd.notna(canon["Receivables"].iloc[-1])

    metrics = calculate_metrics(canon, frequency="annual")
    efqrs = compute_efqrs(metrics, frequency="annual")
    efsd = compute_efsd(metrics, frequency="annual")
    traj = compute_trajectories(metrics, frequency="annual")

    assert efqrs["coverage_pct"] == 100.0
    assert all(c["score"] is not None for c in efqrs["components"])
    assert efsd["coverage_pct"] == 100.0
    assert all(s["score"] is not None for s in efsd["signals"])
    for key in ("Growth", "Cash Conversion", "Leverage", "Operating Margin"):
        assert traj[key]["direction"] in {"Improving", "Stable", "Weakening"}

