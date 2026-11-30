import pandas as pd

from equitylens.fincrux import normalize_fincrux_payload, _period
from equitylens.analysis import (
    canonicalize, calculate_metrics, research_alerts, build_research_analysis
)


def test_fincrux_category_date_column_layout_annual_maps_key_statements():
    payload = {"data": {
        "profit_and_loss": [
            {"Category": "Sales", "Mar 2024": 1000, "Mar 2025": 1200},
            {"Category": "Expenses", "Mar 2024": 800, "Mar 2025": 900},
            {"Category": "Operating Profit", "Mar 2024": 200, "Mar 2025": 300},
            {"Category": "Profit before tax", "Mar 2024": 180, "Mar 2025": 270},
            {"Category": "Net Profit", "Mar 2024": 130, "Mar 2025": 200},
            {"Category": "Interest", "Mar 2024": 20, "Mar 2025": 25},
            {"Category": "OPM %", "Mar 2024": "20%", "Mar 2025": "25%"},
        ],
        "balance_sheet": [
            {"Category": "Equity Capital", "Mar 2024": 100, "Mar 2025": 100},
            {"Category": "Reserves", "Mar 2024": 400, "Mar 2025": 500},
            {"Category": "Borrowings", "Mar 2024": 250, "Mar 2025": 200},
            {"Category": "Total Assets", "Mar 2024": 1000, "Mar 2025": 1200},
        ],
        "cash_flows": [
            {"Category": "Cash from Operating Activity", "Mar 2024": 120, "Mar 2025": 250},
            {"Category": "Cash from Investing Activity", "Mar 2024": -80, "Mar 2025": -100},
            {"Category": "Cash from Financing Activity", "Mar 2024": -20, "Mar 2025": -30},
            {"Category": "Free Cash Flow", "Mar 2024": 60, "Mar 2025": 150},
        ],
    }}
    normalized, raw = normalize_fincrux_payload(payload, "annual")
    assert set(["Profit and loss", "Balance sheet", "Cash flow"]).issubset(normalized)
    assert len(raw["Profit and loss"]) == 7
    canonical = canonicalize(normalized)
    latest = canonical.iloc[-1]
    assert latest["Revenue"] == 1200
    assert latest["Net income"] == 200
    assert latest["Operating income"] == 300
    assert latest["Total assets"] == 1200
    assert latest["Total equity"] == 600
    assert latest["Total debt"] == 200
    assert latest["Operating cash flow"] == 250
    assert latest["Free cash flow"] == 150


def test_quarterly_typo_key_category_schema_and_yoy_growth():
    payload = {"data": {"quaterly_results": [
        {"Category": "Sales", "Sep 2024": 100, "Dec 2024": 105, "Mar 2025": 108, "Jun 2025": 115, "Sep 2025": 125},
        {"Category": "Net Profit", "Sep 2024": 10, "Dec 2024": 11, "Mar 2025": 12, "Jun 2025": 13, "Sep 2025": 15},
        {"Category": "Operating Profit", "Sep 2024": 20, "Dec 2024": 21, "Mar 2025": 22, "Jun 2025": 25, "Sep 2025": 30},
    ]}}
    normalized, _ = normalize_fincrux_payload(payload, "quarterly")
    canonical = canonicalize(normalized)
    metrics = calculate_metrics(canonical, frequency="quarterly")
    assert metrics.iloc[-1]["Revenue"] == 125
    assert metrics.iloc[-1]["Revenue growth %"] == 25
    assert metrics.iloc[-1]["Net income growth %"] == 50
    assert metrics.iloc[-1]["Operating margin %"] == 24


def test_research_assessment_generates_evidence_and_actions():
    frame = pd.DataFrame({
        "Period": pd.to_datetime(["2024-03-31", "2025-03-31"]),
        "Revenue": [1000, 1200], "Total expenses": [800, 1000],
        "Operating income": [200, 200], "Operating margin %": [20, 16.7],
        "Net income": [150, 120], "Total assets": [900, 1100],
        "Total equity": [500, 520], "Total debt": [250, 480],
        "Operating cash flow": [140, 60], "Receivables": [100, 150],
    })
    metrics = calculate_metrics(frame)
    result = build_research_analysis(metrics, "Test Ltd", "annual")
    assert result["stance"] in {"Cautious research stance", "Mixed / balanced research stance"}
    assert any("Revenue" in x for x in result["positives"] + result["concerns"])
    assert result["recommendations"]
    assert research_alerts(metrics)


def test_missing_financial_fields_are_not_fabricated():
    payload = {"data": {"profit_and_loss": [{"Category": "Sales", "Mar 2025": 100}]}}
    normalized, _ = normalize_fincrux_payload(payload, "annual")
    metrics = calculate_metrics(canonicalize(normalized))
    assert pd.isna(metrics.iloc[-1]["Net income"])
    assert pd.isna(metrics.iloc[-1]["CFO / Net income"])


def test_period_formats():
    assert _period("Mar 2025").strftime("%Y-%m-%d") == "2025-03-31"
    assert _period("Sep 2026").strftime("%Y-%m-%d") == "2026-09-30"
    assert _period("Q1 FY2025").strftime("%Y-%m-%d") == "2024-06-30"
    assert _period("TTM") is None

