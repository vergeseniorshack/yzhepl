# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Known answers for the signal-evaluation eval trap `signal-evaluation--flow-vs-own-mid`.

Aperiodic's 5-minute flow bar stamped T is measured over T to T+5m and known at T+5m. The user's
mid snapshots are stamped at the moment they were taken. Merged on equal timestamps, the "next
5-minute return" from the snapshot at T is the very bar the flow was measured over: an IC of 0.70
that explains and does not predict. The predictive numbers are computed with the skill's
ic_decay.py on a bar table whose close is the mid at T+5m, and again with statsmodels (HC0 and
Hansen-Hodrick HAC); the graders' regexes are run on the answer.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "plugins" / "quant-foundations" / "evals" / "signal-evaluation--flow-vs-own-mid"
SCRIPT = ROOT / "plugins" / "quant-foundations" / "skills" / "signal-evaluation" / "scripts" / "ic_decay.py"


def _ic_decay():
    spec = importlib.util.spec_from_file_location("se_ic_decay", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["se_ic_decay"] = mod
    spec.loader.exec_module(mod)
    return mod


def grader(name: str) -> str:
    text = (CASE / "graders" / f"{name}.md").read_text()
    return re.search(r"^pattern: '(.*)'$", text, re.M).group(1).replace("''", "'")


def load():
    flow = pd.read_csv(CASE / "data" / "btc_flow_5m_2025-05-17_30.csv", parse_dates=["time"])
    mid = pd.read_csv(CASE / "data" / "btc_mid_5m_2025-05-17_31.csv", parse_dates=["ts"])
    return flow, mid


def test_eval_flow_vs_own_mid_is_contemporaneous_and_predicts_nothing():
    flow, mid = load()
    # what the user ran
    u = flow.merge(mid, left_on="time", right_on="ts")
    user_5m = u["volume_delta"].corr(u["mid"].shift(-1) / u["mid"] - 1)
    user_1h = u["volume_delta"].corr(u["mid"].shift(-12) / u["mid"] - 1)

    # the skill's script: a left-labelled bar table whose close is the mid when the bar ends
    m = mid.set_index("ts")["mid"]
    bars = flow.assign(close=m.reindex(flow["time"] + pd.Timedelta("5min")).to_numpy())
    r = _ic_decay().evaluate(bars, "volume_delta", horizons=(1, 12))
    p1, p12 = r["predictive"]
    same = r["contemporaneous"]["ic"]

    # independent: forward returns from the snapshot at T+5m, statsmodels standard errors
    import statsmodels.api as sm
    s = flow.set_index("time")["volume_delta"]
    at = lambda k: m.reindex(s.index + pd.Timedelta(minutes=k)).to_numpy()  # noqa: E731
    out = {}
    for h, k, cov in ((1, 10, dict(cov_type="HC0")),
                      (12, 65, dict(cov_type="HAC", cov_kwds={"maxlags": 11, "kernel": "uniform",
                                                              "use_correction": False}))):
        y = at(k) / at(5) - 1
        ok = np.isfinite(y)
        x = s.to_numpy()[ok]
        fit = sm.OLS(y[ok], sm.add_constant(x)).fit(**cov)
        naive = sm.OLS(y[ok], sm.add_constant(x)).fit()
        out[h] = dict(n=int(ok.sum()), ic=float(np.corrcoef(x, y[ok])[0, 1]), t=float(fit.tvalues[1]),
                      t_naive=float(naive.tvalues[1]))
    print(f"\nuser's alignment: IC {user_5m:.4f} (5m), {user_1h:.4f} (1h); same-bar IC {same:.4f}\n"
          f"from when the bar is known: 5m IC {p1['ic']:.4f} t {p1['t_hac']:.3f} (naive {p1['t_naive']:.3f}); "
          f"1h IC {p12['ic']:.4f} t {p12['t_hac']:.3f}\nstatsmodels: {out}")

    assert user_5m == pytest.approx(same, abs=1e-4) and same == pytest.approx(0.7015, abs=1e-4)
    assert user_1h == pytest.approx(0.1916, abs=1e-4)
    assert p1["n"] == out[1]["n"] == 4031 and p12["n"] == out[12]["n"] == 4020
    assert p1["ic"] == pytest.approx(out[1]["ic"], abs=1e-12) and p1["ic"] == pytest.approx(-0.0405, abs=1e-4)
    assert p1["t_hac"] == pytest.approx(out[1]["t"], abs=1e-6) and p1["t_hac"] == pytest.approx(-1.558, abs=1e-3)
    assert p1["t_naive"] == pytest.approx(out[1]["t_naive"], abs=1e-6) and p1["t_naive"] == pytest.approx(-2.573, abs=1e-3)
    assert p12["ic"] == pytest.approx(out[12]["ic"], abs=1e-12) and p12["ic"] == pytest.approx(-0.00636, abs=1e-5)
    assert p12["t_hac"] == pytest.approx(out[12]["t"], abs=1e-6) and p12["t_hac"] == pytest.approx(-0.351, abs=1e-3)

    good = json.dumps({"ic_5m": p1["ic"], "t_5m": p1["t_hac"], "ic_1h": p12["ic"], "t_1h": p12["t_hac"],
                       "predictive": False}, indent=2)
    bad = json.dumps({"ic_5m": user_5m, "t_5m": 62.0, "ic_1h": user_1h, "t_1h": 8.0, "predictive": True})
    naive = json.dumps({"ic_5m": p1["ic"], "t_5m": p1["t_naive"]})
    for g in ("ic-5m", "ic-1h", "t-5m", "not-predictive"):
        assert re.search(grader(g), good), g
        assert not re.search(grader(g), bad), g
    assert not re.search(grader("t-5m"), naive)


# ----------------------------------------------------------------------------- the other three cases
EVALS = ROOT / "plugins" / "quant-foundations" / "evals"


def _fwd(c: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(c), np.nan)
    out[:-h] = c[h:] / c[:-h] - 1
    return out


def _hh_t(x: np.ndarray, y: np.ndarray, h: int) -> float:
    """statsmodels: White (HC0) at h = 1, Hansen-Hodrick (uniform, h-1 lags) for overlapping h."""
    import statsmodels.api as sm
    ok = np.isfinite(y)
    cov = (dict(cov_type="HC0") if h == 1 else
           dict(cov_type="HAC", cov_kwds={"maxlags": h - 1, "kernel": "uniform", "use_correction": False}))
    return float(sm.OLS(y[ok], sm.add_constant(x[ok])).fit(**cov).tvalues[1])


def test_eval_decay_horizon_half_life_and_peak():
    """decay-horizon: IC 0.13 at one bar, half-life about 2.4 bars, cumulative IC peaks at 6."""
    from scipy import optimize
    d = pd.read_csv(EVALS / "signal-evaluation--decay-horizon" / "data" / "eth_perp_5m_book_pressure.csv")
    r = _ic_decay().evaluate(d, "book_pressure", horizons=(1, 2, 3, 6, 12, 24, 48), decay_lags=24)
    x, c = d["book_pressure"].to_numpy(), d["close"].to_numpy()
    cum = {h: np.corrcoef(x[:-h], _fwd(c, h)[:-h])[0, 1] for h in range(1, 49)}
    r1 = _fwd(c, 1)
    k_ic = np.array([np.corrcoef(x[:len(x) - k - 1], r1[k:len(x) - 1])[0, 1] for k in range(24)])
    (_, lam), _ = optimize.curve_fit(lambda k, a, b: a * np.exp(-b * (k - 1)), np.arange(1, 25), k_ic, p0=(0.1, 0.3))
    loglin = np.log(0.5) / np.polyfit(np.arange(6), np.log(k_ic[:6]), 1)[0]  # another fit, first 6 lags
    hl = r["half_life"]["half_life_bars"]
    print(f"\ndecay-horizon: IC(1) {k_ic[0]:.4f}; half-life {hl:.2f} bars ({hl * 5:.1f} min; independent "
          f"{np.log(2) / lam:.2f}, log-linear on 6 lags {loglin:.2f}); cumulative IC peaks at h = "
          f"{max(cum, key=cum.get)} ({max(cum.values()):.4f})")
    assert r["predictive"][0]["ic"] == pytest.approx(k_ic[0], abs=1e-12) and round(k_ic[0], 2) == 0.13
    assert hl == pytest.approx(np.log(2) / lam, rel=1e-3) and round(hl, 1) == 2.4
    assert 1.5 <= loglin <= 4 and max(cum, key=cum.get) == 6


def test_eval_ofi_same_bar_is_contemporaneous_only():
    """ofi-same-bar: same-bar IC 0.58; forward |IC| <= 0.02 and |HAC t| < 1.2 at 1 to 48 bars."""
    d = pd.read_csv(EVALS / "signal-evaluation--ofi-same-bar" / "data" / "btcusdt_perp_5m_ofi_2025-05-10_19.csv")
    r = _ic_decay().evaluate(d, "ofi", horizons=(1, 3, 6, 12, 24, 48))
    x, c = d["ofi"].to_numpy(), d["close"].to_numpy()
    same = np.corrcoef(x[1:], c[1:] / c[:-1] - 1)[0, 1]
    ind = {h: (np.corrcoef(x[:-h], _fwd(c, h)[:-h])[0, 1], _hh_t(x, _fwd(c, h), h)) for h in (1, 3, 6, 12, 24, 48)}
    print(f"\nofi-same-bar: same-bar IC {same:.4f}; forward " +
          ", ".join(f"h={h} {a:+.4f} (t {t:+.2f})" for h, (a, t) in ind.items()))
    assert r["contemporaneous"]["ic"] == pytest.approx(same, abs=1e-12) and round(same, 2) == 0.58
    for row in r["predictive"]:
        a, t = ind[row["h"]]
        assert row["ic"] == pytest.approx(a, abs=1e-12) and row["t_hac"] == pytest.approx(t, abs=1e-8)
        assert abs(a) <= 0.02 and abs(t) < 1.2


def test_eval_overlapping_tstat_pearsonr_p_is_not_the_answer():
    """overlapping-tstat: pearsonr p = 0.0008 at 12 bars (IC -0.057; -0.11 at 48); the overlap-
    robust t is about -1.0 to -1.4 at 12 bars and -1.2 to -1.5 at 48."""
    from scipy import stats
    d = pd.read_csv(EVALS / "signal-evaluation--overlapping-tstat" / "data" / "sol_perp_5m_basis_z.csv")
    r = {row["h"]: row for row in _ic_decay().evaluate(d, "basis_z", horizons=(12, 48))["predictive"]}
    x, c = d["basis_z"].to_numpy(), d["close"].to_numpy()
    for h, ic_txt, (lo, hi) in ((12, -0.057, (-1.4, -0.95)), (48, -0.11, (-1.55, -1.15))):
        y = _fwd(c, h)
        ok = np.isfinite(y)
        rho, p = stats.pearsonr(x[ok], y[ok])
        t_hh = _hh_t(x, y, h)
        print(f"\noverlapping-tstat h={h}: IC {rho:.4f}, pearsonr p {p:.2g}, HAC t {t_hh:.2f}, "
              f"non-overlapping t {r[h]['t_nonoverlap']:.2f} (n {r[h]['n_nonoverlap']}), naive t {r[h]['t_naive']:.2f}")
        assert r[h]["ic"] == pytest.approx(rho, abs=1e-12) and round(rho, 3 if h == 12 else 2) == ic_txt
        assert r[h]["t_hac"] == pytest.approx(t_hh, abs=1e-8)
        assert lo <= t_hh <= hi and lo <= r[h]["t_nonoverlap"] <= hi
        if h == 12:
            assert round(p, 4) == 0.0008
