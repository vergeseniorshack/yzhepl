# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Regression tests for bugs found and fixed during the full-repository audit."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import allocate
import asof_join
import audit_backtest as ab
import carry
import check_data
import coint_test
import dsr
import ic_decay
import liquidation_check as lc
import metrics
import purged_cv
import recompute_pnl as rp
import resample_bars
import scan_lookahead
import settled_funding as sf
import spread_backtest
import tca
import truncation_test
import vol_target


def _bars(n: int = 10, price: float = 100.0) -> pd.DataFrame:
    t = pd.date_range("2025-05-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"time": t, "open": price, "high": price * 1.01, "low": price * 0.99, "close": price})


def test_held_positions_keep_bar_zero():
    bars = _bars(5, 100.0)
    bars["close"] = [105.0, 106.0, 107.0, 108.0, 109.0]
    led = rp.ledger(bars, [1.0, 1.0, 1.0, 1.0, 1.0], interval="1h", positions_are="held")
    assert led["position"].iloc[0] == 1.0
    assert led["gross_pnl"].iloc[0] == pytest.approx(5.0)


def test_compound_sizing_closes_out_after_wipeout():
    bars = pd.DataFrame({
        "time": pd.date_range("2025-05-01", periods=4, freq="1h", tz="UTC"),
        "open": [100.0, 100.0, 40.0, 50.0],
        "high": [100.0, 100.0, 40.0, 50.0],
        "low": [100.0, 40.0, 40.0, 50.0],
        "close": [100.0, 40.0, 40.0, 50.0],
    })
    # 2x leveraged long: wiped out on bar 1 (close 40 -> -120 on 100 capital). Bar 2 must close to 0.
    led = rp.ledger(bars, [2.0, 2.0, 2.0, 2.0], interval="1h", sizing="compound", capital=100.0)
    assert led["position"].iloc[2] == 0.0 and led["position"].iloc[3] == 0.0


def test_liquidation_catches_exit_bar_wipeout_and_validates_mmr():
    bars = pd.DataFrame({
        "time": pd.date_range("2025-05-01", periods=3, freq="1h", tz="UTC"),
        "open": [100.0, 100.0, 40.0],
        "high": [100.0, 100.0, 40.0],
        "low": [100.0, 100.0, 40.0],
        "close": [100.0, 100.0, 40.0],
    })
    # Enter 2x long on bar 1, exit to 0 at bar 2 open (40) -> equity goes negative on exit bar.
    led = rp.ledger(bars, [2.0, 0.0, 0.0], interval="1h", sizing="fixed-notional", capital=100.0)
    res = lc.check(bars, led, capital=100.0, mmr=0.005)
    assert res["liquidated"] is True
    with pytest.raises(ValueError, match="mmr"):
        lc.check(bars, led, capital=100.0, mmr=1.0)


def test_c11_oos_warns_on_negative_in_sample_sharpe():
    t = pd.date_range("2025-05-01", periods=40, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)
    net = np.concatenate([-0.02 + rng.normal(0, 0.005, 20), -0.005 + rng.normal(0, 0.005, 20)])
    led = pd.DataFrame({"time": t, "net_pnl": net})
    led.attrs = {"sizing": "fixed-notional", "capital": 1.0}
    args = SimpleNamespace(capital=1.0, interval="1h", oos_start="2025-05-01 20:00:00Z")
    st, _ = ab.c11_oos(args, led)
    assert st == ab.WARN


def test_truncation_test_catches_inf_and_missing_columns():
    df = pd.DataFrame({"time": pd.date_range("2025-05-01", periods=40, freq="1h", tz="UTC"), "x": np.arange(40.0)})
    assert truncation_test._mismatch(np.array([1.0, np.inf]), np.array([np.inf, -np.inf]), 1e-12).all()

    def leaky_cols(d):
        # Category only appears in the future half -> disappears when truncated.
        cats = np.where(d["x"] > 30, "future_cat", "base")
        return pd.get_dummies(pd.Series(cats, index=d.index), dtype=float)

    res = truncation_test.truncation_test(leaky_cols, df, cuts=5)
    assert res["columns"]["future_cat"]["leaks"] is True


def test_scan_lookahead_ignores_docstrings_and_catches_target_pos_shift():
    code = '''"""Example: never do x.shift(-1) or center=True."""\ntarget_pos = sig.shift(-1)\n'''
    findings = scan_lookahead.scan_code(code, "test.py")
    assert len(findings) == 1
    assert findings[0]["rule"] == "negative-shift" and findings[0]["severity"] == "leak"


def test_asof_join_can_be_chained():
    t = pd.date_range("2025-05-01", periods=10, freq="5min", tz="UTC")
    bars = pd.DataFrame({"time": t, "close": np.arange(10.0)})
    r1 = pd.DataFrame({"time": t[::2], "f1": np.arange(5.0)})
    r2 = pd.DataFrame({"time": t[::2], "f2": np.arange(5.0) * 2})
    j1 = asof_join.asof_join(bars, r1, left_known=t + pd.Timedelta("5min"),
                             right_known=r1["time"] + pd.Timedelta("10min"))
    j2 = asof_join.asof_join(j1, r2, left_known=t + pd.Timedelta("5min"),
                             right_known=r2["time"] + pd.Timedelta("10min"))
    assert "f1" in j2.columns and "f2" in j2.columns


def test_check_data_catches_nonpositive_ohlc_and_ask_sz_and_resample_rejects_unsorted():
    bars = _bars(5, 100.0)
    bars.loc[2, ["open", "high", "low", "close"]] = 0.0
    rep = check_data.check(bars, kind="bars", interval="1h")
    assert {r["check"]: r["status"] for r in rep.rows}["ohlc"] == "fail"

    q = pd.DataFrame({
        "ts_event": pd.date_range("2025-05-01", periods=3, freq="1s", tz="UTC"),
        "bid_px": [100.0, 100.0, 100.0], "ask_px": [101.0, 101.0, 101.0],
        "bid_sz": [1.0, 1.0, 1.0], "ask_sz": [1.0, 0.0, 1.0],
    })
    rep_q = check_data.check(q, kind="quotes", venue="binance")
    assert {r["check"]: r["status"] for r in rep_q.rows}["sizes"] == "fail"

    unsorted = _bars(12, 100.0).iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="not sorted"):
        resample_bars.resample_bars(unsorted, "1h", "4h")


def test_dsr_degenerate_matrix_and_valid_json(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 50)
    M = np.column_stack([x, x, x, x, x])
    e = dsr.effective_trials(M)
    assert e["effective_n"] >= 1
    out = tmp_path / "dsr.json"
    dsr.main(["--sr", "0.0", "--sr-units", "period", "--n-obs", "100", "--n-trials", "10", "--json", str(out)])
    parsed = json.loads(out.read_text())
    assert parsed["min_trl_obs_vs_sr0"] is None


def test_purged_cv_guards_small_n_and_scales_logistic():
    t0 = np.arange(3)
    with pytest.raises(ValueError, match="need at least"):
        purged_cv.PurgedKFold(n_splits=5, t1=t0 + 1, t0=t0)
    m = purged_cv.make_model("logistic")
    assert hasattr(m, "steps") and any("standardscaler" in name for name, _ in m.steps)


def test_metrics_guards_wipeout_cagr_and_short_acf_lags():
    r = np.array([-0.5, -0.6, -1.2, 0.1, 0.1, 0.1])
    res = metrics.compute(r, 365.0, acf_lags=50, min_years=0.0)
    assert res["cagr"] is None and res["acf_lags"] == len(r) - 1


def test_ic_with_ci_is_finite_when_ic_is_zero():
    x = np.linspace(-1.0, 1.0, 50)
    y = x ** 2 - np.mean(x ** 2)  # symmetric around 0 -> exact correlation 0
    r = ic_decay.ic_with_ci(x, y, lags=0)
    assert abs(r["ic"]) < 1e-12 and math.isfinite(r["ci_low"]) and math.isfinite(r["ci_high"])


def test_funding_iso_z_and_validations():
    with pytest.raises(ValueError, match="positive"):
        sf.fixed_schedule(pd.Timestamp("2025-05-01", tz="UTC"), pd.Timestamp("2025-05-02", tz="UTC"), 0)
    df = pd.DataFrame({
        "settle_ts": pd.date_range("2025-05-01 08:00", periods=3, freq="8h", tz="UTC"),
        "rate": [1e-4, 1e-4, 1e-4], "interval_h": [8.0, 8.0, 8.0],
    })
    with pytest.raises(ValueError, match="side"):
        carry.ledger(df, "buy", notional=1000.0)


def test_tca_missing_fill_mid_sets_at_fill_and_drift_to_nan():
    t0 = pd.Timestamp("2025-05-12 14:00", tz="UTC")
    q = pd.DataFrame({"ts": [t0, t0 + pd.Timedelta("5min")], "bid_px": [99.9, 100.9], "ask_px": [100.1, 101.1]})
    orders = pd.DataFrame([("A", 1, 10.0, t0, t0, t0 + pd.Timedelta("5min"))],
                          columns=["order_id", "side", "target_qty", "decision_ts", "arrival_ts", "end_ts"])
    # Fill at exact first quote timestamp -> strict=True finds no prior mid -> at_fill/drift must be NaN.
    fills = pd.DataFrame([(t0, "A", 10.0, 100.2, 0.0)], columns=["ts", "order_id", "qty", "price", "fee"])
    per = tca.shortfall(orders, fills, tca.Market(quotes=q))
    assert np.isnan(per["at_fill"].iloc[0]) and np.isnan(per["drift"].iloc[0])
    assert per["execution"].iloc[0] == pytest.approx(2.0)


def test_vol_target_zero_vol_goes_flat_and_band_respects_cap():
    idx = pd.date_range("2025-05-01", periods=60, freq="1D", tz="UTC")
    r = pd.Series(0.0, index=idx)
    w = vol_target.target_weights(r, target=0.2, ppy=365.0, hl_bars=5.0, cap=2.0, warmup=10)
    assert (w.dropna() == 0.0).all()
    w2 = pd.Series(2.0, index=idx)
    r2 = pd.Series(0.05, index=idx)
    held, _ = vol_target.hold(w2, r2, band=0.2, cap=2.0)
    assert held.max() <= 2.0 + 1e-12


def test_johansen_zero_first_component_and_spread_backtest_high_r2():
    rng = np.random.default_rng(42)
    n = 300
    x = np.cumsum(rng.normal(0, 0.01, n))
    # First series is pure noise; second and third are tightly cointegrated.
    Y = np.column_stack([np.cumsum(rng.normal(0, 0.01, n)), x, x + rng.normal(0, 1e-4, n)])
    res = coint_test.johansen(Y)
    assert np.all(np.isfinite(res["first_vector_normalised"]))

    lb = pd.Series(np.log(100000.0) + x)
    la = lb + pd.Series(rng.normal(0, 1e-5, n))
    _, _, sd = spread_backtest.trailing_fit(la, lb, window=50)
    assert (sd.dropna() > 0).all()


def test_allocate_prices_aligns_before_pct_change(tmp_path):
    t = pd.date_range("2025-05-01", periods=30, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    a = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 30)))
    b = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 30)))
    # Asset B only has prices on every second bar (mixed calendar/frequency).
    b_sparse = np.where(np.arange(30) % 2 == 0, b, np.nan)
    f = tmp_path / "prices.csv"
    pd.DataFrame({"time": t, "A": a, "B": b_sparse}).to_csv(f, index=False)
    args = SimpleNamespace(input=str(f), time_col="time", source="file", sample="btc-5m",
                           dataset=None, prices=True, cov="sample")
    ret, _ = allocate.load_panel(args)
    assert len(ret) == 14

