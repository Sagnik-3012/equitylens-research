import pandas as pd
from equitylens.analysis import normalize_statement, canonicalize, calculate_metrics, research_alerts, ml_anomaly_screen


def test_normalize_finnhub_series():
    payload = {"series": {"annual": [{"period": "2025-03-31", "v": [
        {"label": "Revenue", "concept": "us-gaap_Revenue", "value": 1000, "unit": "INR"},
        {"label": "Net income", "concept": "us-gaap_NetIncome", "value": 120, "unit": "INR"},
    ]}]}}
    frame = normalize_statement(payload, "Income statement", "annual")
    assert len(frame) == 2
    assert frame.iloc[0]["Value"] == 1000


def test_metrics_and_flags():
    base = pd.DataFrame([
        {"Period": pd.Timestamp("2024-03-31"), "Revenue": 100, "Net income": 15, "Operating cash flow": 5, "Total assets": 200, "Total equity": 100, "Total debt": 100},
        {"Period": pd.Timestamp("2025-03-31"), "Revenue": 120, "Net income": 12, "Operating cash flow": 4, "Total assets": 220, "Total equity": 110, "Total debt": 110},
    ])
    metrics = calculate_metrics(base)
    assert round(metrics.iloc[-1]["Net margin %"], 2) == 10.0
    alerts = research_alerts(metrics)
    assert any(a["Signal"] == "Weak cash conversion" for a in alerts)


def test_anomaly_screen_requires_12_periods():
    frame = pd.DataFrame({"Period": pd.date_range("2020-01-01", periods=5, freq="YE"), "Revenue": range(100, 105), "Net income": range(10, 15), "Total assets": range(200, 205), "Operating cash flow": range(9, 14), "Total debt": range(20, 25)})
    metrics = calculate_metrics(frame)
    result, note = ml_anomaly_screen(metrics)
    assert result.empty
    assert "at least 12" in note


def test_quarterly_growth_uses_same_quarter_prior_year():
    frame = pd.DataFrame({
        "Period": pd.date_range("2024-03-31", periods=5, freq="QE"),
        "Revenue": [100, 110, 120, 130, 125],
        "Net income": [10, 11, 12, 13, 12],
    })
    metrics = calculate_metrics(frame, frequency="quarterly")
    assert round(metrics.iloc[-1]["Revenue growth %"], 2) == 25.0


def test_equitylens_resilience_signal_is_bounded():
    from equitylens.analysis import equitylens_resilience_signal
    frame = pd.DataFrame([
        {"Period": pd.Timestamp("2024-03-31"), "Revenue": 100, "Net income": 10,
         "Operating cash flow": 11, "Total assets": 100, "Total debt": 10},
        {"Period": pd.Timestamp("2025-03-31"), "Revenue": 120, "Net income": 14,
         "Operating cash flow": 16, "Total assets": 110, "Total debt": 11},
    ])
    metrics = calculate_metrics(frame)
    signal = equitylens_resilience_signal(metrics)
    assert signal["score"] is not None
    assert 0 <= signal["score"] <= 100


def test_prowess_profit_after_tax_and_operating_cash_flow_aliases():
    source = pd.DataFrame([
        {"Period": pd.Timestamp("2025-03-31"), "Statement": "Prowess",
         "Line item": "Profit / (loss) after tax for the year", "Value": 29_474, "Unit": "INR_CRORE"},
        {"Period": pd.Timestamp("2025-03-31"), "Statement": "Prowess",
         "Line item": "Net cash flow from operating activities (indirect method)", "Value": 33_986, "Unit": "INR_CRORE"},
        {"Period": pd.Timestamp("2025-03-31"), "Statement": "Prowess",
         "Line item": "Long term borrowings", "Value": 5_000, "Unit": "INR_CRORE"},
    ])
    out = canonicalize({"Prowess": source})
    assert out.loc[0, "Net income"] == 29_474
    assert out.loc[0, "Operating cash flow"] == 33_986
    assert out.loc[0, "Long-term debt"] == 5_000
