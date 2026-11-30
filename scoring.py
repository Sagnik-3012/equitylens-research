"""Proprietary EquityLens scoring, cross-statement divergence, trajectories & deterioration signals.

Implements:
1. EFQRS — EquityLens Financial Quality & Resilience Score (0–100, 5 weighted components):
     EFQRS = 0.25*GQ + 0.25*ECI + 0.20*BSR + 0.15*CER + 0.15*OC
2. EFSD  — EquityLens Financial Signal Divergence (0–100 + historical Z-scores, 4 signals):
     EFSD  = sum(w_i * D_i) across Growth-Cash, Profit-Cash, Asset-Earnings, Debt-Performance
3. Directional Trajectories (Improving / Stable / Weakening):
     Growth, Cash Conversion, Leverage, Operating Margin
4. Financial Deterioration Event Definition (Y_t in {0, 1} historical audit & Phase-2 ML readiness):
     Transparent rule-based evaluation of the 5 deterioration conditions without fabricating
     untrained/uncalibrated ML probabilities.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, val)))


def _piecewise(val: float | None, points: list[tuple[float, float]]) -> float | None:
    """Linear piecewise interpolation mapping a raw financial ratio to a 0-100 score."""
    if val is None or pd.isna(val):
        return None
    x = float(val)
    if x <= points[0][0]:
        return float(points[0][1])
    if x >= points[-1][0]:
        return float(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return float(y1)
            return float(y0 + (x - x0) / (x1 - x0) * (y1 - y0))
    return float(points[-1][1])


def _val(row: pd.Series, col: str) -> float | None:
    v = row.get(col)
    return None if v is None or pd.isna(v) else float(v)


def _weighted_avg(items: list[tuple[float | None, float]]) -> float | None:
    valid = [(v, w) for v, w in items if v is not None and pd.notna(v) and w > 0]
    if not valid:
        return None
    total_w = sum(w for _, w in valid)
    return float(sum(v * w for v, w in valid) / total_w)


def _historical_z(series: pd.Series, current_value: float | None, min_obs: int = 4) -> float | None:
    """Compute standardized z-score of current_value against available issuer history."""
    if current_value is None or pd.isna(current_value):
        return None
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < min_obs:
        return None
    std = float(clean.std(ddof=1))
    if std <= 1e-9:
        return 0.0
    mean = float(clean.mean())
    return float((float(current_value) - mean) / std)


def efqrs_band(score: float | None) -> str:
    if score is None or pd.isna(score):
        return "Insufficient data"
    if score >= 80:
        return "Strong financial quality and resilience"
    if score >= 65:
        return "Above-average financial characteristics"
    if score >= 50:
        return "Mixed financial profile"
    if score >= 35:
        return "Weakening financial characteristics"
    return "High financial vulnerability indicators"


def efsd_band(score: float | None) -> str:
    if score is None or pd.isna(score):
        return "Insufficient data"
    if score >= 75:
        return "High cross-statement divergence"
    if score >= 50:
        return "Elevated divergence — warrants closer investigation"
    if score >= 25:
        return "Moderate divergence — minor friction"
    return "Low divergence — statements broadly corroborate"


def _divergence_status(score: float | None) -> str:
    if score is None or pd.isna(score):
        return "Unavailable"
    if score >= 70:
        return "High Divergence"
    if score >= 45:
        return "Elevated Divergence"
    if score >= 20:
        return "Mild Divergence"
    return "Aligned"


# ======================================================================
# 1. EFQRS — EquityLens Financial Quality & Resilience Score
# ======================================================================

def _score_growth_quality(metrics: pd.DataFrame) -> dict[str, Any]:
    """Component A: Growth Quality (GQ — 25%).

    Combines growth magnitude (Revenue, Operating Profit, Net Income, CFO),
    direction (acceleration vs prior period), and coherence via the divergence
    penalty D_g = max(0, g_Revenue - g_CFO) (and revenue-vs-operating-profit spread).
    """
    row = metrics.iloc[-1]
    prev = metrics.iloc[-2] if len(metrics) >= 2 else None

    g_rev = _val(row, "Revenue growth %")
    g_op = _val(row, "Operating income growth %")
    g_ni = _val(row, "Net income growth %")
    g_cfo = _val(row, "CFO growth %")

    # Map growth percentages smoothly to 0-100 (rewarding sustainable double-digit progress without extreme saturation).
    growth_curve = [(-25.0, 5.0), (-10.0, 22.0), (0.0, 45.0), (8.0, 68.0), (15.0, 84.0), (25.0, 95.0), (40.0, 100.0)]
    s_rev = _piecewise(g_rev, growth_curve)
    s_op = _piecewise(g_op, growth_curve)
    s_ni = _piecewise(g_ni, growth_curve)
    s_cfo = _piecewise(g_cfo, growth_curve)

    base_score = _weighted_avg([(s_rev, 0.25), (s_op, 0.25), (s_ni, 0.25), (s_cfo, 0.25)])
    if base_score is None:
        return {
            "key": "GQ", "name": "Growth Quality (GQ)", "weight": 0.25, "score": None,
            "submetrics": {}, "evidence": "Insufficient multi-period growth observations to score Growth Quality.",
        }

    # Divergence penalty: D_g = max(0, g_Revenue - g_CFO), plus revenue-vs-EBIT gap.
    d_rev_cfo = max(0.0, g_rev - g_cfo) if (g_rev is not None and g_cfo is not None) else None
    d_rev_op = max(0.0, g_rev - g_op) if (g_rev is not None and g_op is not None) else None

    penalty = 0.0
    z_dg = None
    if d_rev_cfo is not None:
        # Smooth penalty up to 24 pts for large revenue-over-CFO divergence
        abs_pen = min(24.0, (d_rev_cfo / 50.0) * 24.0)
        z_dg = _historical_z(metrics.get("Revenue-CFO Divergence (pp)", pd.Series(dtype=float)), d_rev_cfo)
        z_pen = min(8.0, max(0.0, z_dg * 4.0)) if z_dg is not None else 0.0
        penalty += min(28.0, abs_pen + z_pen)
    if d_rev_op is not None and d_rev_op > 5.0:
        penalty += min(10.0, ((d_rev_op - 5.0) / 30.0) * 10.0)

    # Direction adjustment: reward improving growth trajectory slightly, trim decelerating growth.
    dir_adj = 0.0
    if prev is not None:
        prev_rev = _val(prev, "Revenue growth %")
        prev_op = _val(prev, "Operating income growth %")
        deltas = []
        if g_rev is not None and prev_rev is not None:
            deltas.append(g_rev - prev_rev)
        if g_op is not None and prev_op is not None:
            deltas.append(g_op - prev_op)
        if deltas:
            avg_delta = float(np.mean(deltas))
            dir_adj = float(np.clip(avg_delta * 0.25, -5.0, 5.0))

    final_score = round(_clamp(base_score - penalty + dir_adj), 1)

    ev_parts = []
    if g_rev is not None:
        ev_parts.append(f"Rev {g_rev:+.1f}%")
    if g_op is not None:
        ev_parts.append(f"EBIT {g_op:+.1f}%")
    if g_ni is not None:
        ev_parts.append(f"PAT {g_ni:+.1f}%")
    if g_cfo is not None:
        ev_parts.append(f"CFO {g_cfo:+.1f}%")
    if d_rev_cfo is not None:
        ev_parts.append(f"D_g(Rev−CFO)={d_rev_cfo:.1f}pp (penalty −{penalty:.1f})")

    return {
        "key": "GQ",
        "name": "Growth Quality (GQ)",
        "weight": 0.25,
        "score": final_score,
        "submetrics": {
            "YoY Revenue Growth %": round(g_rev, 2) if g_rev is not None else None,
            "YoY Operating Profit Growth %": round(g_op, 2) if g_op is not None else None,
            "YoY Net Income Growth %": round(g_ni, 2) if g_ni is not None else None,
            "YoY CFO Growth %": round(g_cfo, 2) if g_cfo is not None else None,
            "Divergence Penalty D_g (pp)": round(d_rev_cfo, 2) if d_rev_cfo is not None else None,
            "D_g Historical Z-Score": round(z_dg, 2) if z_dg is not None else None,
            "Coherence Penalty Applied": round(penalty, 1),
        },
        "evidence": " · ".join(ev_parts),
    }


def _score_earnings_cash_integrity(metrics: pd.DataFrame, frequency: str) -> dict[str, Any]:
    """Component B: Earnings-to-Cash Integrity (ECI — 25%).

    Prioritizes multi-period cumulative cash conversion (sum CFO / sum Net Income over
    latest 3-5 periods) alongside latest CFO/NI, CFO/Revenue, and FCF/Net Income.
    """
    row = metrics.iloc[-1]
    cfo_ni = _val(row, "CFO / Net income")
    cfo_rev = _val(row, "CFO / Revenue %")
    fcf_ni = _val(row, "FCF / Net income")
    latest_ni = _val(row, "Net income")
    latest_cfo = _val(row, "Operating cash flow")

    # Compute 3-5 period cumulative ECI directly on available recent non-null pairs.
    win = 5 if frequency.lower() == "annual" else 8
    pairs = metrics[["Operating cash flow", "Net income"]].dropna().tail(win)
    n_pairs = len(pairs)
    sum_cfo = float(pairs["Operating cash flow"].sum()) if n_pairs >= 2 else None
    sum_ni = float(pairs["Net income"].sum()) if n_pairs >= 2 else None

    eci_multi: float | None = None
    if sum_cfo is not None and sum_ni is not None:
        if sum_ni > 0:
            eci_multi = sum_cfo / sum_ni
        elif sum_ni <= 0 and sum_cfo <= 0:
            eci_multi = -1.0  # Cumulative losses AND cash burn

    # Handle loss-making latest year gracefully
    if latest_ni is not None and latest_ni <= 0:
        if latest_cfo is not None and latest_cfo > 0:
            s_latest_eci = 55.0  # Positive cash flow despite accounting loss
        elif latest_cfo is not None:
            s_latest_eci = 10.0  # Both accounting loss and cash burn
        else:
            s_latest_eci = None
    else:
        s_latest_eci = _piecewise(
            cfo_ni, [(-0.2, 5.0), (0.0, 15.0), (0.5, 38.0), (0.8, 65.0), (1.0, 85.0), (1.25, 96.0), (1.6, 100.0)]
        )

    s_multi_eci = _piecewise(
        eci_multi, [(-0.2, 5.0), (0.0, 15.0), (0.5, 38.0), (0.8, 68.0), (1.0, 88.0), (1.25, 97.0), (1.6, 100.0)]
    )
    s_cfo_rev = _piecewise(
        cfo_rev, [(-5.0, 5.0), (0.0, 20.0), (5.0, 50.0), (12.0, 75.0), (20.0, 92.0), (30.0, 100.0)]
    )
    s_fcf_ni = _piecewise(
        fcf_ni, [(-0.5, 10.0), (0.0, 35.0), (0.4, 65.0), (0.75, 85.0), (1.0, 96.0), (1.3, 100.0)]
    )

    score = _weighted_avg([
        (s_multi_eci, 0.45),
        (s_latest_eci, 0.25),
        (s_cfo_rev, 0.15),
        (s_fcf_ni, 0.15),
    ])
    if score is None:
        return {
            "key": "ECI", "name": "Earnings-to-Cash Integrity (ECI)", "weight": 0.25, "score": None,
            "submetrics": {}, "evidence": "Operating cash flow or earnings history unavailable.",
        }

    # Diagnostic interpretation of single-year vs cumulative cash conversion
    diagnostic = "Cash backing aligns with multi-period earnings."
    if eci_multi is not None and cfo_ni is not None and (latest_ni is None or latest_ni > 0):
        if eci_multi < 0.70 and cfo_ni >= 1.0:
            diagnostic = "Caution: strong single-period CFO/NI masks weaker multi-period cumulative conversion."
        elif eci_multi < 0.75:
            diagnostic = "Warning: earnings have been persistently cash-poor across recent periods."
        elif eci_multi >= 1.15:
            diagnostic = "Strong: cumulative operating cash flow consistently exceeds accounting net income."
        elif cfo_ni < 0.75 and eci_multi >= 0.90:
            diagnostic = "Watch: latest-period cash conversion dipped below an otherwise solid multi-year trend."

    ev_parts = []
    if eci_multi is not None:
        ev_parts.append(f"Cumulative ECI ({n_pairs}P)={eci_multi:.2f}x")
    if cfo_ni is not None and (latest_ni is None or latest_ni > 0):
        ev_parts.append(f"Latest CFO/NI={cfo_ni:.2f}x")
    if cfo_rev is not None:
        ev_parts.append(f"CFO/Rev={cfo_rev:.1f}%")
    if fcf_ni is not None:
        ev_parts.append(f"FCF/NI={fcf_ni:.2f}x")
    ev_parts.append(diagnostic)

    return {
        "key": "ECI",
        "name": "Earnings-to-Cash Integrity (ECI)",
        "weight": 0.25,
        "score": round(_clamp(score), 1),
        "submetrics": {
            f"Cumulative CFO/NI ({n_pairs}P)": round(eci_multi, 2) if eci_multi is not None else None,
            "Latest CFO / Net Income": round(cfo_ni, 2) if cfo_ni is not None else None,
            "CFO / Revenue %": round(cfo_rev, 2) if cfo_rev is not None else None,
            "FCF / Net Income": round(fcf_ni, 2) if fcf_ni is not None else None,
            "Diagnostic": diagnostic,
        },
        "evidence": " · ".join(ev_parts),
    }


def _score_balance_sheet_stress(metrics: pd.DataFrame) -> dict[str, Any]:
    """Component C: Balance Sheet Stress Resistance (BSR — 20%).

    Evaluates Debt/Equity, Debt/Assets, Current Ratio, Interest Coverage,
    Cash/Debt cushion, and Leverage Evolution ΔL = (Debt_t - Debt_{t-1}) / Debt_{t-1}.
    """
    row = metrics.iloc[-1]
    prev = metrics.iloc[-2] if len(metrics) >= 2 else None

    d_eq = _val(row, "Debt / Equity")
    d_as = _val(row, "Debt / Assets %")
    curr_r = _val(row, "Current ratio")
    int_cov = _val(row, "Interest coverage")
    cash_debt = _val(row, "Cash / Debt")
    debt_now = _val(row, "Total debt")
    debt_prev = _val(prev, "Total debt") if prev is not None else None
    assets_now = _val(row, "Total assets")

    # Leverage evolution ΔL with zero/near-zero debt guardrail
    delta_l_pct = _val(row, "Debt growth %")
    s_debt_trend: float | None = None
    debt_trend_note = None
    virtually_debt_free = (
        debt_now is not None
        and assets_now is not None
        and assets_now > 0
        and (debt_now / assets_now) < 0.03
    )
    if virtually_debt_free:
        s_debt_trend = 95.0
        debt_trend_note = "Virtually debt-free (<3% of assets)"
    elif delta_l_pct is not None:
        s_debt_trend = _piecewise(
            delta_l_pct, [(-25.0, 98.0), (-5.0, 85.0), (0.0, 75.0), (10.0, 62.0), (25.0, 42.0), (50.0, 20.0), (100.0, 5.0)]
        )
    elif debt_now is not None and debt_prev is not None and debt_prev == 0 and debt_now > 0:
        s_debt_trend = 35.0
        debt_trend_note = "Newly levered from zero prior debt"

    s_de = _piecewise(d_eq, [(0.0, 100.0), (0.25, 92.0), (0.5, 80.0), (1.0, 60.0), (1.5, 40.0), (2.5, 18.0), (4.0, 5.0)])
    s_da = _piecewise(d_as, [(0.0, 100.0), (10.0, 92.0), (20.0, 80.0), (35.0, 58.0), (50.0, 35.0), (70.0, 10.0)])
    s_ic = _piecewise(int_cov, [(0.0, 5.0), (1.5, 22.0), (3.0, 50.0), (6.0, 75.0), (12.0, 92.0), (25.0, 100.0)])
    if s_ic is None and virtually_debt_free:
        s_ic = 95.0  # Minimal/no interest burden on debt-free balance sheets
    s_cr = _piecewise(curr_r, [(0.5, 10.0), (0.9, 35.0), (1.2, 65.0), (1.6, 85.0), (2.2, 95.0), (3.5, 90.0)])
    s_cash = _piecewise(cash_debt, [(0.05, 20.0), (0.25, 45.0), (0.5, 65.0), (1.0, 88.0), (2.0, 100.0)])

    score = _weighted_avg([
        (s_da, 0.25),
        (s_de, 0.20),
        (s_ic, 0.25),
        (s_cr, 0.10),
        (s_cash, 0.05),
        (s_debt_trend, 0.15),
    ])
    if score is None:
        return {
            "key": "BSR", "name": "Balance Sheet Stress Resistance (BSR)", "weight": 0.20, "score": None,
            "submetrics": {}, "evidence": "Balance-sheet debt, assets, and coverage inputs unavailable.",
        }

    ev_parts = []
    if d_as is not None:
        ev_parts.append(f"Debt/Assets={d_as:.1f}%")
    if d_eq is not None:
        ev_parts.append(f"D/E={d_eq:.2f}x")
    if int_cov is not None:
        ev_parts.append(f"Int.Cov={int_cov:.1f}x")
    if curr_r is not None:
        ev_parts.append(f"Curr.Ratio={curr_r:.2f}x")
    if debt_trend_note:
        ev_parts.append(debt_trend_note)
    elif delta_l_pct is not None:
        ev_parts.append(f"ΔDebt={delta_l_pct:+.1f}%")

    return {
        "key": "BSR",
        "name": "Balance Sheet Stress Resistance (BSR)",
        "weight": 0.20,
        "score": round(_clamp(score), 1),
        "submetrics": {
            "Debt / Assets %": round(d_as, 2) if d_as is not None else None,
            "Debt / Equity": round(d_eq, 2) if d_eq is not None else None,
            "Interest Coverage": round(int_cov, 2) if int_cov is not None else None,
            "Current Ratio": round(curr_r, 2) if curr_r is not None else None,
            "Cash / Debt": round(cash_debt, 2) if cash_debt is not None else None,
            "Leverage Evolution ΔL %": round(delta_l_pct, 2) if delta_l_pct is not None else debt_trend_note,
        },
        "evidence": " · ".join(ev_parts),
    }


def _score_capital_efficiency(metrics: pd.DataFrame) -> dict[str, Any]:
    """Component D: Capital Efficiency & Retention (CER — 15%).

    Evaluates ROE, ROA, Reserves/Retained Earnings growth, Asset-vs-Earnings
    growth efficiency, and incremental earnings-to-assets CER_growth = ΔNI / ΔAssets
    (with strict denominator guardrails).
    """
    row = metrics.iloc[-1]
    roe = _val(row, "ROE (ending equity) %")
    roa = _val(row, "ROA (ending assets) %")
    res_g = _val(row, "Reserves growth %")
    asset_g = _val(row, "Asset growth %")
    ni_g = _val(row, "Net income growth %")
    cer_inc = _val(row, "Incremental NI / Incremental Assets")

    s_roe = _piecewise(roe, [(-10.0, 5.0), (0.0, 18.0), (8.0, 48.0), (15.0, 75.0), (22.0, 92.0), (32.0, 100.0)])
    s_roa = _piecewise(roa, [(-5.0, 5.0), (0.0, 18.0), (4.0, 48.0), (8.0, 74.0), (14.0, 92.0), (20.0, 100.0)])
    s_res = _piecewise(res_g, [(-15.0, 12.0), (0.0, 45.0), (8.0, 72.0), (15.0, 88.0), (25.0, 98.0)])

    # CER_growth = ΔNI / ΔAssets (only scored when denominator guardrail passed: ΔAssets > 2% of prior assets)
    s_cer_inc = _piecewise(
        cer_inc, [(-0.15, 10.0), (0.0, 32.0), (0.05, 58.0), (0.10, 78.0), (0.18, 93.0), (0.30, 100.0)]
    )

    # Asset vs Net Income growth coherence (rewarding capital-light compounding)
    s_asset_coh: float | None = None
    if asset_g is not None and ni_g is not None:
        spread = ni_g - asset_g
        s_asset_coh = _piecewise(spread, [(-30.0, 15.0), (-10.0, 42.0), (0.0, 68.0), (10.0, 86.0), (25.0, 98.0)])

    score = _weighted_avg([
        (s_roe, 0.30),
        (s_roa, 0.25),
        (s_cer_inc, 0.20),
        (s_res, 0.15),
        (s_asset_coh, 0.10),
    ])
    if score is None:
        return {
            "key": "CER", "name": "Capital Efficiency & Retention (CER)", "weight": 0.15, "score": None,
            "submetrics": {}, "evidence": "Equity, asset, or return inputs unavailable.",
        }

    ev_parts = []
    if roe is not None:
        ev_parts.append(f"ROE={roe:.1f}%")
    if roa is not None:
        ev_parts.append(f"ROA={roa:.1f}%")
    if cer_inc is not None:
        ev_parts.append(f"ΔNI/ΔAssets={cer_inc:.2f}")
    else:
        ev_parts.append("ΔNI/ΔAssets=N/A (asset-change guardrail)")
    if res_g is not None:
        ev_parts.append(f"Reserves Δ={res_g:+.1f}%")

    return {
        "key": "CER",
        "name": "Capital Efficiency & Retention (CER)",
        "weight": 0.15,
        "score": round(_clamp(score), 1),
        "submetrics": {
            "ROE (ending equity) %": round(roe, 2) if roe is not None else None,
            "ROA (ending assets) %": round(roa, 2) if roa is not None else None,
            "Incremental ΔNI / ΔAssets": round(cer_inc, 3) if cer_inc is not None else "Guarded (ΔAssets <= 2%)",
            "Reserves Growth %": round(res_g, 2) if res_g is not None else None,
            "Asset Growth %": round(asset_g, 2) if asset_g is not None else None,
        },
        "evidence": " · ".join(ev_parts),
    }


def _score_operating_consistency(metrics: pd.DataFrame) -> dict[str, Any]:
    """Component E: Operating Consistency (OC — 15%).

    Uses 1 / (1 + sigma) normalized stability scores across observed periods
    for Operating Margin, Net Margin, Revenue Growth, CFO/Revenue, and Debt/Assets.
    Requires at least 3 periods for a metric to compute volatility.
    """
    def _stability(col: str, scale: float) -> tuple[float | None, float | None, float | None]:
        if col not in metrics.columns:
            return None, None, None
        s = pd.to_numeric(metrics[col], errors="coerce").dropna()
        if len(s) < 3:
            return None, None, None
        sigma = float(s.std(ddof=1))
        raw_inv = 1.0 / (1.0 + sigma / 100.0)  # Exact 1 / (1 + sigma_decimal)
        norm_score = _clamp((1.0 / (1.0 + sigma / scale)) * 100.0)
        return norm_score, sigma, raw_inv

    s_opm, sig_opm, raw_oc_opm = _stability("Operating margin %", scale=6.0)
    s_nm, sig_nm, _ = _stability("Net margin %", scale=6.0)
    s_revg, sig_revg, _ = _stability("Revenue growth %", scale=20.0)
    s_cfo, sig_cfo, _ = _stability("CFO / Revenue %", scale=8.0)
    s_debt, sig_debt, _ = _stability("Debt / Assets %", scale=10.0)

    score = _weighted_avg([
        (s_opm, 0.30),
        (s_nm, 0.20),
        (s_revg, 0.20),
        (s_cfo, 0.15),
        (s_debt, 0.15),
    ])
    if score is None:
        return {
            "key": "OC", "name": "Operating Consistency (OC)", "weight": 0.15, "score": None,
            "submetrics": {}, "evidence": "At least 3 historical periods are needed to measure operating consistency.",
        }

    ev_parts = []
    if sig_opm is not None:
        ev_parts.append(f"σ(OPM)={sig_opm:.1f}pp (OC_margin={raw_oc_opm:.3f})")
    if sig_revg is not None:
        ev_parts.append(f"σ(RevG)={sig_revg:.1f}pp")
    if sig_cfo is not None:
        ev_parts.append(f"σ(CFO/Rev)={sig_cfo:.1f}pp")
    if sig_debt is not None:
        ev_parts.append(f"σ(Debt/Assets)={sig_debt:.1f}pp")

    return {
        "key": "OC",
        "name": "Operating Consistency (OC)",
        "weight": 0.15,
        "score": round(_clamp(score), 1),
        "submetrics": {
            "OPM Volatility σ (pp)": round(sig_opm, 2) if sig_opm is not None else None,
            "OC_margin = 1/(1+σ_dec)": round(raw_oc_opm, 4) if raw_oc_opm is not None else None,
            "Net Margin Volatility σ (pp)": round(sig_nm, 2) if sig_nm is not None else None,
            "Revenue Growth Volatility σ (pp)": round(sig_revg, 2) if sig_revg is not None else None,
            "CFO/Revenue Volatility σ (pp)": round(sig_cfo, 2) if sig_cfo is not None else None,
            "Debt/Assets Volatility σ (pp)": round(sig_debt, 2) if sig_debt is not None else None,
        },
        "evidence": " · ".join(ev_parts),
    }


def compute_efqrs(metrics: pd.DataFrame, frequency: str = "annual") -> dict[str, Any]:
    """Compute the 5-component EquityLens Financial Quality & Resilience Score (0–100)."""
    if metrics.empty:
        return {
            "score": None,
            "band": "Insufficient data",
            "coverage_pct": 0.0,
            "components": [],
            "note": "No mapped financial history available to calculate EFQRS.",
        }

    components = [
        _score_growth_quality(metrics),
        _score_earnings_cash_integrity(metrics, frequency=frequency),
        _score_balance_sheet_stress(metrics),
        _score_capital_efficiency(metrics),
        _score_operating_consistency(metrics),
    ]

    available = [c for c in components if c["score"] is not None]
    covered_weight = sum(c["weight"] for c in available)
    coverage_pct = round(covered_weight * 100.0, 1)

    if len(available) >= 2 and covered_weight > 0:
        composite = round(
            sum(c["score"] * c["weight"] for c in available) / covered_weight, 1
        )
    else:
        composite = None

    for c in components:
        c["effective_weight"] = (
            round(c["weight"] / covered_weight, 3) if (c["score"] is not None and covered_weight > 0) else 0.0
        )

    note = (
        "EFQRS = 0.25·GQ + 0.25·ECI + 0.20·BSR + 0.15·CER + 0.15·OC (proportionally re-weighted when a "
        "component lacks source inputs; requires at least 2 components). Score bands are heuristic analytical "
        "classifications, not empirically calibrated credit ratings or investment recommendations."
    )
    return {
        "score": composite,
        "band": efqrs_band(composite),
        "coverage_pct": coverage_pct,
        "components": components,
        "note": note,
    }


# ======================================================================
# 2. EFSD — EquityLens Financial Signal Divergence
# ======================================================================

def _row_divergence_series(metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute historical period-by-period raw divergence indicators for Z-score standardization."""
    out = pd.DataFrame(index=metrics.index)

    # D1 raw: max(0, RevGrowth - CFOGrowth) + 0.5*max(0, NIGrowth - CFOGrowth) + 0.5*max(0, RecGrowth - RevGrowth)
    rev_g = pd.to_numeric(metrics.get("Revenue growth %"), errors="coerce")
    ni_g = pd.to_numeric(metrics.get("Net income growth %"), errors="coerce")
    cfo_g = pd.to_numeric(metrics.get("CFO growth %"), errors="coerce")
    rec_gap = pd.to_numeric(metrics.get("Receivables minus revenue growth (pp)"), errors="coerce")

    d1_rev = np.maximum(0.0, rev_g - cfo_g)
    d1_ni = np.maximum(0.0, ni_g - cfo_g)
    d1_rec = np.maximum(0.0, rec_gap)
    d1 = d1_rev.copy()
    d1 = np.where(pd.notna(d1) & pd.notna(d1_ni), d1 + 0.5 * d1_ni, np.where(pd.notna(d1), d1, d1_ni))
    d1 = np.where(pd.notna(d1) & pd.notna(d1_rec), d1 + 0.5 * d1_rec, d1)
    out["D1_raw"] = d1

    # D2 raw: Profit-Cash shortfall max(0, 1.0 - CFO/NI) * 100 + positive accrual intensity (NI - CFO)/Assets * 100
    cfo_ni = pd.to_numeric(metrics.get("CFO / Net income"), errors="coerce")
    ni = pd.to_numeric(metrics.get("Net income"), errors="coerce")
    cfo = pd.to_numeric(metrics.get("Operating cash flow"), errors="coerce")
    assets = pd.to_numeric(metrics.get("Total assets"), errors="coerce")
    shortfall = np.where((ni > 0) & pd.notna(cfo_ni), np.maximum(0.0, 1.0 - cfo_ni) * 100.0, np.nan)
    accrual = np.where((assets > 0) & pd.notna(ni) & pd.notna(cfo), np.maximum(0.0, (ni - cfo) / assets) * 100.0, np.nan)
    out["D2_raw"] = np.where(pd.notna(shortfall) & pd.notna(accrual), shortfall + 2.0 * accrual, shortfall)

    # D3 raw: Asset growth outpacing Net Income growth max(0, AssetGrowth - NIGrowth)
    asset_g = pd.to_numeric(metrics.get("Asset growth %"), errors="coerce")
    out["D3_raw"] = np.where(pd.notna(asset_g) & pd.notna(ni_g), np.maximum(0.0, asset_g - ni_g), np.nan)

    # D4 raw: Debt growth outpacing Operating Profit growth max(0, DebtGrowth - EBITGrowth)
    debt_g = pd.to_numeric(metrics.get("Debt growth %"), errors="coerce")
    op_g = pd.to_numeric(metrics.get("Operating income growth %"), errors="coerce")
    out["D4_raw"] = np.where(pd.notna(debt_g) & pd.notna(op_g), np.maximum(0.0, debt_g - op_g), np.nan)
    return out


def compute_efsd(metrics: pd.DataFrame, frequency: str = "annual") -> dict[str, Any]:
    """Compute the 4-signal EquityLens Financial Signal Divergence (0–100, higher = more inconsistent)."""
    if metrics.empty:
        return {
            "score": None,
            "mean_z_score": None,
            "band": "Insufficient data",
            "signals": [],
            "note": "No mapped financial history available to calculate EFSD.",
        }

    row = metrics.iloc[-1]
    prev = metrics.iloc[-2] if len(metrics) >= 2 else None
    hist_div = _row_divergence_series(metrics)

    # --- Signal 1: Growth-Cash Divergence ---
    rev_g = _val(row, "Revenue growth %")
    ni_g = _val(row, "Net income growth %")
    cfo_g = _val(row, "CFO growth %")
    rec_gap = _val(row, "Receivables minus revenue growth (pp)")
    d1_raw = _val(hist_div.iloc[-1], "D1_raw")
    d1_z = _historical_z(hist_div["D1_raw"], d1_raw)

    d1_score = _piecewise(d1_raw, [(0.0, 5.0), (10.0, 22.0), (25.0, 48.0), (45.0, 72.0), (75.0, 92.0), (110.0, 100.0)])
    # Extra flag if revenue & profit grew while CFO fell negatively
    if d1_score is not None and rev_g is not None and rev_g > 5 and cfo_g is not None and cfo_g < -10:
        d1_score = _clamp(d1_score + 12.0)

    d1_ev = []
    if rev_g is not None and cfo_g is not None:
        d1_ev.append(f"RevG {rev_g:+.1f}% vs CFOG {cfo_g:+.1f}%")
    if ni_g is not None and cfo_g is not None:
        d1_ev.append(f"PATG {ni_g:+.1f}% vs CFOG {cfo_g:+.1f}%")
    if rec_gap is not None:
        d1_ev.append(f"RecG−RevG {rec_gap:+.1f}pp")

    # --- Signal 2: Profit-Cash Divergence ---
    cfo_ni = _val(row, "CFO / Net income")
    cum_cfo_ni = _val(row, "Cumulative CFO / NI")
    ni_now = _val(row, "Net income")
    cfo_now = _val(row, "Operating cash flow")
    d2_raw = _val(hist_div.iloc[-1], "D2_raw")
    d2_z = _historical_z(hist_div["D2_raw"], d2_raw)

    d2_parts: list[tuple[float | None, float]] = []
    if ni_now is not None and ni_now > 0 and cfo_ni is not None:
        s_lat = _piecewise(1.0 - cfo_ni, [(-0.2, 5.0), (0.0, 12.0), (0.2, 35.0), (0.5, 68.0), (0.9, 90.0), (1.3, 100.0)])
        d2_parts.append((s_lat, 0.50))
    if cum_cfo_ni is not None:
        s_cum = _piecewise(1.0 - cum_cfo_ni, [(-0.2, 5.0), (0.0, 12.0), (0.2, 38.0), (0.5, 72.0), (0.9, 95.0)])
        d2_parts.append((s_cum, 0.35))
    if cfo_ni is not None and cum_cfo_ni is not None:
        # Deteriorating gap vs multi-period norm
        deterioration = max(0.0, cum_cfo_ni - cfo_ni)
        s_det = _piecewise(deterioration, [(0.0, 5.0), (0.15, 25.0), (0.35, 58.0), (0.7, 90.0)])
        d2_parts.append((s_det, 0.15))
    d2_score = _weighted_avg(d2_parts)
    if d2_score is None and ni_now is not None and cfo_now is not None and ni_now > 0 and cfo_now < 0:
        d2_score = 92.0

    d2_ev = []
    if cfo_ni is not None:
        d2_ev.append(f"Latest CFO/NI={cfo_ni:.2f}x")
    if cum_cfo_ni is not None:
        d2_ev.append(f"Cumulative CFO/NI={cum_cfo_ni:.2f}x")
    if ni_now is not None and cfo_now is not None and ni_now > 0 and cfo_now < 0:
        d2_ev.append("Positive profit with negative operating cash flow")

    # --- Signal 3: Asset-Earnings Divergence ---
    asset_g = _val(row, "Asset growth %")
    cer_inc = _val(row, "Incremental NI / Incremental Assets")
    d3_raw = _val(hist_div.iloc[-1], "D3_raw")
    d3_z = _historical_z(hist_div["D3_raw"], d3_raw)

    d3_parts: list[tuple[float | None, float]] = []
    if d3_raw is not None:
        d3_parts.append((_piecewise(d3_raw, [(0.0, 8.0), (8.0, 25.0), (18.0, 50.0), (35.0, 78.0), (60.0, 96.0)]), 0.65))
    if cer_inc is not None and asset_g is not None and asset_g > 5.0:
        # Expanding assets yielding negative or tiny incremental profit
        d3_parts.append((_piecewise(cer_inc, [(-0.15, 92.0), (0.0, 72.0), (0.04, 45.0), (0.10, 20.0), (0.20, 8.0)]), 0.35))
    d3_score = _weighted_avg(d3_parts)

    d3_ev = []
    if asset_g is not None:
        d3_ev.append(f"AssetG={asset_g:+.1f}%")
    if ni_g is not None:
        d3_ev.append(f"PATG={ni_g:+.1f}%")
    if cer_inc is not None:
        d3_ev.append(f"ΔNI/ΔAssets={cer_inc:.2f}")

    # --- Signal 4: Debt-Performance Divergence ---
    debt_g = _val(row, "Debt growth %")
    op_g = _val(row, "Operating income growth %")
    debt_assets = _val(row, "Debt / Assets %")
    prev_da = _val(prev, "Debt / Assets %") if prev is not None else None
    ic_now = _val(row, "Interest coverage")
    ic_prev = _val(prev, "Interest coverage") if prev is not None else None
    d4_raw = _val(hist_div.iloc[-1], "D4_raw")
    d4_z = _historical_z(hist_div["D4_raw"], d4_raw)

    # Guardrail: virtually debt-free companies (<3% Debt/Assets) have negligible debt-performance friction.
    if debt_assets is not None and debt_assets < 3.0:
        d4_score = 5.0
        d4_ev = [f"Minimal leverage (Debt/Assets={debt_assets:.1f}%)"]
    else:
        d4_parts: list[tuple[float | None, float]] = []
        if d4_raw is not None:
            d4_parts.append((_piecewise(d4_raw, [(0.0, 8.0), (10.0, 25.0), (25.0, 52.0), (50.0, 78.0), (90.0, 96.0)]), 0.55))
        if debt_assets is not None and prev_da is not None:
            da_jump = max(0.0, debt_assets - prev_da)
            d4_parts.append((_piecewise(da_jump, [(0.0, 8.0), (3.0, 28.0), (7.0, 58.0), (14.0, 88.0)]), 0.25))
        if ic_now is not None and ic_prev is not None and ic_prev > 0:
            ic_drop_pct = max(0.0, (ic_prev - ic_now) / ic_prev * 100.0)
            d4_parts.append((_piecewise(ic_drop_pct, [(0.0, 8.0), (15.0, 28.0), (35.0, 62.0), (60.0, 92.0)]), 0.20))
        d4_score = _weighted_avg(d4_parts)
        d4_ev = []
        if debt_g is not None and op_g is not None:
            d4_ev.append(f"DebtG {debt_g:+.1f}% vs EBITG {op_g:+.1f}%")
        if debt_assets is not None and prev_da is not None:
            d4_ev.append(f"Δ(Debt/Assets)={debt_assets - prev_da:+.1f}pp")
        if ic_now is not None:
            d4_ev.append(f"Int.Cov={ic_now:.1f}x")

    signals = [
        {
            "key": "D1", "name": "Growth–Cash Divergence", "weight": 0.25,
            "score": round(_clamp(d1_score), 1) if d1_score is not None else None,
            "z_score": round(d1_z, 2) if d1_z is not None else None,
            "status": _divergence_status(d1_score),
            "evidence": " · ".join(d1_ev) if d1_ev else "Insufficient growth/CFO overlap.",
        },
        {
            "key": "D2", "name": "Profit–Cash Divergence", "weight": 0.25,
            "score": round(_clamp(d2_score), 1) if d2_score is not None else None,
            "z_score": round(d2_z, 2) if d2_z is not None else None,
            "status": _divergence_status(d2_score),
            "evidence": " · ".join(d2_ev) if d2_ev else "Insufficient profit/CFO overlap.",
        },
        {
            "key": "D3", "name": "Asset–Earnings Divergence", "weight": 0.25,
            "score": round(_clamp(d3_score), 1) if d3_score is not None else None,
            "z_score": round(d3_z, 2) if d3_z is not None else None,
            "status": _divergence_status(d3_score),
            "evidence": " · ".join(d3_ev) if d3_ev else "Insufficient balance-sheet/earnings history.",
        },
        {
            "key": "D4", "name": "Debt–Performance Divergence", "weight": 0.25,
            "score": round(_clamp(d4_score), 1) if d4_score is not None else None,
            "z_score": round(d4_z, 2) if d4_z is not None else None,
            "status": _divergence_status(d4_score),
            "evidence": " · ".join(d4_ev) if d4_ev else "Insufficient debt/operating-profit history.",
        },
    ]

    avail = [s for s in signals if s["score"] is not None]
    covered_w = sum(s["weight"] for s in avail)
    composite = round(sum(s["score"] * s["weight"] for s in avail) / covered_w, 1) if avail and covered_w > 0 else None
    z_vals = [s["z_score"] for s in avail if s["z_score"] is not None]
    mean_z = round(float(np.mean(z_vals)), 2) if z_vals else None

    note = (
        "EFSD = Σ w_i · D_i measures internal inconsistency across Income Statement, Cash Flow, and Balance Sheet "
        "(0 = fully aligned, 100 = high divergence). Presented separately from EFQRS. A high EFSD is a prompt for "
        "deeper footnote review, NOT evidence of fraud or imminent distress."
    )
    return {
        "score": composite,
        "mean_z_score": mean_z,
        "band": efsd_band(composite),
        "coverage_pct": round(covered_w * 100.0, 1),
        "signals": signals,
        "note": note,
    }


# ======================================================================
# 3. Directional Trajectories (Improving / Stable / Weakening)
# ======================================================================

def compute_trajectories(metrics: pd.DataFrame, frequency: str = "annual") -> dict[str, dict[str, str]]:
    """Classify multi-period direction for Growth, Cash Conversion, Leverage, and Margin."""
    if len(metrics) < 2:
        return {
            "Growth": {"direction": "Insufficient data", "detail": "Need at least 2 periods."},
            "Cash Conversion": {"direction": "Insufficient data", "detail": "Need at least 2 periods."},
            "Leverage": {"direction": "Insufficient data", "detail": "Need at least 2 periods."},
            "Operating Margin": {"direction": "Insufficient data", "detail": "Need at least 2 periods."},
        }

    row = metrics.iloc[-1]
    prev = metrics.iloc[-2]

    # Growth trajectory
    rg_now, rg_prev = _val(row, "Revenue growth %"), _val(prev, "Revenue growth %")
    op_now, op_prev = _val(row, "Operating income growth %"), _val(prev, "Operating income growth %")
    if rg_now is not None and rg_prev is not None:
        diff = rg_now - rg_prev
        if diff >= 3.0 or (rg_now > 10 and (op_now is None or op_now >= rg_now)):
            g_dir = "Improving"
        elif diff <= -3.0 or rg_now < 0:
            g_dir = "Weakening"
        else:
            g_dir = "Stable"
        g_det = f"Revenue growth {rg_prev:+.1f}% → {rg_now:+.1f}%"
    elif rg_now is not None:
        g_dir = "Improving" if rg_now >= 10 else "Weakening" if rg_now < 0 else "Stable"
        g_det = f"Latest YoY revenue growth {rg_now:+.1f}%"
    else:
        g_dir, g_det = "Insufficient data", "Revenue growth history unavailable."

    # Cash conversion trajectory
    cc_now, cc_prev = _val(row, "CFO / Net income"), _val(prev, "CFO / Net income")
    cum_cc = _val(row, "Cumulative CFO / NI")
    if cc_now is not None and cc_prev is not None:
        diff = cc_now - cc_prev
        if diff >= 0.15 or (cc_now >= 1.0 and diff >= -0.05):
            cc_dir = "Improving" if diff >= 0.10 else "Stable"
        elif diff <= -0.15 or cc_now < 0.7:
            cc_dir = "Weakening"
        else:
            cc_dir = "Stable"
        cc_det = f"CFO/NI {cc_prev:.2f}x → {cc_now:.2f}x" + (f" (cum. {cum_cc:.2f}x)" if cum_cc is not None else "")
    else:
        cc_dir, cc_det = "Insufficient data", "Multi-period CFO/NI unavailable."

    # Leverage trajectory (lower Debt/Assets = Improving!)
    da_now, da_prev = _val(row, "Debt / Assets %"), _val(prev, "Debt / Assets %")
    if da_now is not None and da_prev is not None:
        diff = da_now - da_prev
        if da_now < 3.0 and da_prev < 3.0:
            lev_dir = "Stable"
            lev_det = f"Minimal debt ({da_now:.1f}% of assets)"
        elif diff <= -2.0:
            lev_dir = "Improving"
            lev_det = f"Deleveraging: Debt/Assets {da_prev:.1f}% → {da_now:.1f}%"
        elif diff >= 2.5:
            lev_dir = "Weakening"
            lev_det = f"Rising leverage: Debt/Assets {da_prev:.1f}% → {da_now:.1f}%"
        else:
            lev_dir = "Stable"
            lev_det = f"Debt/Assets {da_prev:.1f}% → {da_now:.1f}%"
    else:
        lev_dir, lev_det = "Insufficient data", "Multi-period balance-sheet leverage unavailable."

    # Operating margin trajectory
    opm_now, opm_prev = _val(row, "Operating margin %"), _val(prev, "Operating margin %")
    if opm_now is not None and opm_prev is not None:
        diff = opm_now - opm_prev
        if diff >= 1.0:
            m_dir = "Improving"
        elif diff <= -1.0:
            m_dir = "Weakening"
        else:
            m_dir = "Stable"
        m_det = f"OPM {opm_prev:.1f}% → {opm_now:.1f}% ({diff:+.1f}pp)"
    else:
        m_dir, m_det = "Insufficient data", "Operating margin history unavailable."

    return {
        "Growth": {"direction": g_dir, "detail": g_det},
        "Cash Conversion": {"direction": cc_dir, "detail": cc_det},
        "Leverage": {"direction": lev_dir, "detail": lev_det},
        "Operating Margin": {"direction": m_dir, "detail": m_det},
    }


# ======================================================================
# 4. Financial Deterioration Event Definition (Y_t) & Phase-2 Readiness
# ======================================================================

def evaluate_deterioration_signals(metrics: pd.DataFrame, frequency: str = "annual") -> dict[str, Any]:
    """Evaluate the 5 Financial Deterioration Event conditions across historical periods.

    Defines Y_t = 1 if >= 2 of the 5 deterioration triggers fire in period t:
      1. Material OPM decline (ΔOPM <= -2.0 pp)
      2. Material cash-conversion drop (CFO/NI < 0.70 or ΔCFO/NI <= -0.25)
      3. Significant leverage increase (ΔDebt/Assets >= +5.0 pp or Debt growth >= +25%)
      4. Interest coverage erosion (drop >= 25% or falling below 2.5x)
      5. Substantial CFO/Revenue decline (ΔCFO/Rev <= -3.0 pp)

    Important: Does NOT output a fabricated ML probability. Reports observed historical
    event triggers and an honest heuristic watchlist tier until a cross-sectional
    multi-company training corpus is calibrated in Phase 2.
    """
    if len(metrics) < 2:
        return {
            "latest_triggers": [],
            "trigger_count": 0,
            "watchlist_tier": "Insufficient data",
            "historical_events": pd.DataFrame(),
            "model_status": "Phase 2 pending — requires multi-company point-in-time training corpus",
        }

    records: list[dict[str, Any]] = []
    latest_triggers: list[dict[str, str]] = []

    for idx in range(1, len(metrics)):
        cur = metrics.iloc[idx]
        prv = metrics.iloc[idx - 1]
        fired: list[dict[str, str]] = []

        opm_c, opm_p = _val(cur, "Operating margin %"), _val(prv, "Operating margin %")
        if opm_c is not None and opm_p is not None and (opm_c - opm_p) <= -2.0:
            fired.append({"Condition": "Material OPM decline", "Observed": f"{opm_p:.1f}% → {opm_c:.1f}% ({opm_c - opm_p:+.1f}pp)"})

        cc_c, cc_p = _val(cur, "CFO / Net income"), _val(prv, "CFO / Net income")
        ni_c = _val(cur, "Net income")
        if ni_c is not None and ni_c > 0 and cc_c is not None:
            if cc_c < 0.70 or (cc_p is not None and (cc_c - cc_p) <= -0.25):
                fired.append({"Condition": "Cash-conversion deterioration", "Observed": f"CFO/NI={cc_c:.2f}x" + (f" (prior {cc_p:.2f}x)" if cc_p is not None else "")})

        da_c, da_p = _val(cur, "Debt / Assets %"), _val(prv, "Debt / Assets %")
        dg_c = _val(cur, "Debt growth %")
        if (da_c is not None and da_p is not None and (da_c - da_p) >= 5.0) or (dg_c is not None and dg_c >= 25.0 and (da_c is None or da_c >= 10.0)):
            fired.append({"Condition": "Significant leverage increase", "Observed": f"Debt/Assets={da_c:.1f}%" if da_c is not None else f"ΔDebt={dg_c:+.1f}%"})

        ic_c, ic_p = _val(cur, "Interest coverage"), _val(prv, "Interest coverage")
        if ic_c is not None and (ic_c < 2.5 or (ic_p is not None and ic_p > 0 and (ic_c / ic_p - 1.0) <= -0.25)):
            fired.append({"Condition": "Interest coverage erosion", "Observed": f"Int.Cov={ic_c:.2f}x" + (f" (prior {ic_p:.2f}x)" if ic_p is not None else "")})

        cr_c, cr_p = _val(cur, "CFO / Revenue %"), _val(prv, "CFO / Revenue %")
        if cr_c is not None and cr_p is not None and (cr_c - cr_p) <= -3.0:
            fired.append({"Condition": "CFO / Revenue drop", "Observed": f"{cr_p:.1f}% → {cr_c:.1f}% ({cr_c - cr_p:+.1f}pp)"})

        y_event = 1 if len(fired) >= 2 else 0
        records.append({
            "Period": pd.to_datetime(cur["Period"]).strftime("%Y-%m-%d"),
            "Triggers Fired": len(fired),
            "Deterioration Event (Y_t)": y_event,
            "Active Conditions": "; ".join(f["Condition"] for f in fired) if fired else "None",
        })
        if idx == len(metrics) - 1:
            latest_triggers = fired

    count = len(latest_triggers)
    if count >= 3:
        tier = "Elevated deterioration signals"
    elif count >= 1:
        tier = "Moderate deterioration watch"
    else:
        tier = "Low current deterioration signals"

    return {
        "latest_triggers": latest_triggers,
        "trigger_count": count,
        "watchlist_tier": tier,
        "historical_events": pd.DataFrame(records),
        "model_status": (
            "Supervised deterioration probability is intentionally withheld until trained & calibrated on a "
            "multi-company, point-in-time historical panel dataset (Phase 2). Displayed counts reflect observed "
            "rule-based deterioration conditions in the issuer's reported statements."
        ),
    }
