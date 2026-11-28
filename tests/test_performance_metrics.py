# free signals: https://194-242-56-10.sslip.io/m/gh
"""Known answers for performance-metrics (plugins/quant-foundations/skills/performance-metrics).

Offline: identities, Lo (2002) eta, the Sharpe interval's coverage, agreement with quantstats and
empyrical once they get the right periods, and the library traps the skill warns about.
Network (-m network): domain check 1.8 on Aperiodic's free BTC 5m sample, and the NVDA 1h
weekday/weekend split. Run with -s to see the printed numbers the SKILL.md quotes.
"""
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

import metrics
import qsio

warnings.filterwarnings("ignore")


def _daily(n=730, seed=5, mu=0.0015, sd=0.02):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    return pd.Series(rng.normal(mu, sd, n), index=idx)


# ----------------------------------------------------------------------------- annualisation
def test_periods_per_year_24_7_and_equity():
    got = {i: qsio.periods_per_year(i) for i in ("5m", "1h", "1d")}
    print("periods per year, 24/7:", got, "| equity 1d:", qsio.periods_per_year("1d", "equity"))
    assert got == {"5m": 105120, "1h": 8760, "1d": 365}
    assert qsio.periods_per_year("1d", "equity") == 252
    print("252 on 5m bars understates Sharpe by sqrt(105120/252) =", round(math.sqrt(105120 / 252), 1),
          f"x; on daily crypto by sqrt(365/252) = {math.sqrt(365 / 252):.2f}")
    assert round(math.sqrt(105120 / 252), 1) == 20.4 and round(math.sqrt(365 / 252), 2) == 1.20


def test_interval_inferred_and_mismatch_refused():
    t = pd.Series(pd.date_range("2025-05-01", periods=100, freq="5min", tz="UTC"))
    ppy, sec, how = metrics.resolve_periods(t)
    assert (ppy, sec) == (105120, 300) and "24/7" in how
    with pytest.raises(SystemExit, match="spaced"):
        metrics.resolve_periods(t, interval="1h")
    with pytest.raises(SystemExit, match="interval"):
        metrics.resolve_periods(None)


def test_equity_series_on_24_7_calendar_is_flagged():
    idx = pd.bdate_range("2023-01-02", periods=300, tz="UTC")  # weekdays only
    r = np.random.default_rng(0).normal(0, 0.01, 300)
    res = metrics.compute(r, 365, times=pd.Series(idx), interval_seconds=86400)
    assert any("weekend" in w for w in res["warnings"])
    assert any("span" in w for w in res["warnings"])  # 300 obs at 365/yr is not 420 calendar days


# ----------------------------------------------------------------------------- identities
def test_constant_returns_exact():
    r = np.full(730, 0.001)
    res = metrics.compute(r, 365)
    assert res["total_return"] == pytest.approx(1.001 ** 730 - 1, rel=1e-12)
    assert res["cagr"] == pytest.approx(1.001 ** 365 - 1, rel=1e-12)
    assert res["max_drawdown"] == 0.0 and res["longest_underwater_periods"] == 0
    assert res["volatility_annual"] == pytest.approx(0.0, abs=1e-15)


def test_hand_built_drawdown_path():
    r = np.array([0.1, -0.2, 0.05, 0.1, 0.2, -0.1])
    dd = metrics.drawdowns(r)
    # equity 1, 1.1, 0.88, 0.924, 1.0164, 1.21968, 1.097712
    assert dd["max_drawdown"] == pytest.approx(0.88 / 1.1 - 1, abs=1e-15)
    assert (dd["peak_index"], dd["trough_index"], dd["recovery_index"]) == (1, 2, 5)
    assert dd["longest_underwater_periods"] == 4 and not dd["longest_underwater_ongoing"]
    first_loss = metrics.drawdowns(np.array([-0.1, 0.0, 0.0]))
    assert first_loss["max_drawdown"] == pytest.approx(-0.1)  # a first-period loss counts
    assert first_loss["longest_underwater_ongoing"]


def test_cagr_refused_under_a_year_reported_after():
    r = _daily(30).to_numpy()
    res = metrics.compute(r, 365)
    assert res["cagr"] is None and "not annualised" in res["cagr_note"]
    assert metrics.compute(_daily(365).to_numpy(), 365)["cagr"] is not None


# ----------------------------------------------------------------------------- Lo (2002)
def test_lo_eta_ar1_known_answer_and_simulation():
    from scipy.signal import lfilter
    eta = metrics.lo_eta_ar1(12, 0.2)
    print(f"Lo eta(12), AR(1) rho = 0.2: {eta:.3f} vs sqrt(12) = {math.sqrt(12):.3f}; "
          f"sqrt scaling overstates the annual Sharpe by {math.sqrt(12) / eta - 1:.0%}")
    assert round(eta, 3) == 2.879
    assert round(math.sqrt(12) / eta - 1, 2) == 0.20
    rng = np.random.default_rng(0)
    rho, n = 0.2, 12 * 200_000
    x = lfilter([1.0], [1.0, -rho], rng.normal(0, 0.04 * math.sqrt(1 - rho ** 2), n)) + 0.01
    y = x.reshape(-1, 12).sum(1)
    sim = (y.mean() / y.std()) / (x.mean() / x.std())
    print(f"simulated SR(12)/SR(1) over {n:,} draws: {sim:.3f}")
    assert abs(sim - eta) < 0.01
    assert metrics.lo_eta(12, []) == pytest.approx(math.sqrt(12))


def test_monthly_returns_snap_to_12_and_lo_adjustment_bites():
    """Calendar months are 28-31 days apart: 12 a year, not 365/31. The eval case
    performance-metrics--smoothed-monthly uses this series (AR(1) 0.5, smoothed returns)."""
    from scipy.signal import lfilter
    t = pd.Series(pd.date_range("2015-01-31", periods=120, freq="ME", tz="UTC"))
    ppy, _, how = metrics.resolve_periods(t)
    assert ppy == 12 and "monthly" in how
    rng = np.random.default_rng(11)
    r = 0.006 + lfilter([1.0], [1.0, -0.5], rng.normal(0, 0.02, 120)) * np.sqrt(0.75)
    res = metrics.compute(r, 12)
    print(f"smoothed monthly fund: sqrt(12) Sharpe {res['sharpe_annual']:.2f}, Lo-adjusted "
          f"{res['sharpe_annual_lo']:.2f}, lag-1 autocorrelation {res['acf'][0]:.2f}")
    assert res["autocorrelation_significant"] and res["sharpe_if_252"] is None
    assert round(res["sharpe_annual"], 2) == 1.40 and round(res["sharpe_annual_lo"], 2) == 0.90


# ----------------------------------------------------------------------------- Sharpe interval
def test_sharpe_interval_coverage_normal():
    rng = np.random.default_rng(3)
    true_sr, T, reps = 0.1, 500, 2000
    x = rng.normal(true_sr * 0.01, 0.01, (reps, T))
    sr = x.mean(1) / x.std(1, ddof=1)
    se = np.array([metrics.sharpe_se(s, T) for s in sr])
    cover = np.mean(np.abs(sr - true_sr) <= 1.959964 * se)
    print(f"95% Sharpe interval coverage over {reps} normal samples of {T}: {cover:.3f}")
    assert 0.93 <= cover <= 0.97


# ----------------------------------------------------------------------------- libraries
def test_agrees_with_quantstats_and_empyrical_given_the_periods():
    pytest.importorskip("quantstats")
    pytest.importorskip("empyrical")
    s = _daily()
    for ppy, rf in ((365, 0.0), (365, 0.04), (105120, 0.0)):
        chk = metrics.library_check(s.to_numpy(), ppy, rf=rf, times=s.index)
        print(f"ppy {ppy}, rf {rf}: max |diff| vs libraries", chk["max_abs_diff"])
        assert set(chk["max_abs_diff"]) == {"quantstats", "empyrical"}
        assert max(chk["max_abs_diff"].values()) < 1e-9


def test_library_defaults_are_equity_defaults():
    ep = pytest.importorskip("empyrical")
    qs = pytest.importorskip("quantstats")
    s = _daily()
    ours = metrics.compute(s.to_numpy(), 365)
    qs_default, ep_default = qs.stats.sharpe(s), ep.sharpe_ratio(s.values)
    print(f"daily crypto: Sharpe {ours['sharpe_annual']:.4f} at 365; quantstats default {qs_default:.4f}, "
          f"empyrical default {ep_default:.4f}")
    assert qs_default == pytest.approx(ours["sharpe_annual"] * math.sqrt(252 / 365), rel=1e-12)
    assert ep_default == pytest.approx(qs_default, rel=1e-12)


def test_empyrical_risk_free_is_per_period():
    ep = pytest.importorskip("empyrical")
    s = _daily()
    wrong = ep.sharpe_ratio(s.values, risk_free=0.04, annualization=365)
    right = ep.sharpe_ratio(s.values, risk_free=1.04 ** (1 / 365) - 1, annualization=365)
    ours = metrics.compute(s.to_numpy(), 365, rf=0.04)["sharpe_annual"]
    print(f"empyrical risk_free=0.04 (annual passed as per-period): {wrong:.1f}; per-period rf: {right:.2f}")
    assert right == pytest.approx(ours, rel=1e-12) and round(right, 2) == 1.09
    assert round(wrong, 1) == -37.2


def test_sortino_over_all_periods_not_losers_only():
    s = _daily()
    r = s.to_numpy()
    ours = metrics.compute(r, 365)["sortino_annual"]
    wrong = r.mean() / r[r < 0].std(ddof=1) * math.sqrt(365)
    print(f"Sortino, downside deviation over all periods: {ours:.2f}; std of the losing days only: {wrong:.2f}")
    assert round(ours, 2) == 1.78 and round(wrong, 2) == 2.07


def test_tearsheet_uses_the_periods(tmp_path):
    pytest.importorskip("quantstats")
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-05-01", periods=8640, freq="5min", tz="UTC")
    r = rng.normal(1.5e-5, 1.2e-3, len(idx))
    out = metrics.tearsheet(r, 105120, str(tmp_path / "t.html"), times=idx)
    html = open(out).read()
    want = metrics.compute(r, 105120)["sharpe_annual"]
    print(f"tearsheet Sharpe cell for 30 days of seeded 5m returns: {want:.2f} (252 would print "
          f"{want * math.sqrt(252 / 105120):.2f})")
    assert f"Sharpe</td><td>{want:.2f}</td>" in html


def test_cli_end_to_end(tmp_path, capsys):
    s = _daily(800)
    f = tmp_path / "rets.csv"
    pd.DataFrame({"time": s.index, "ret": s.values}).to_csv(f, index=False)
    res = metrics.main(["--input", str(f), "--json", str(tmp_path / "o.json"), "--bootstrap", "200"])
    md = capsys.readouterr().out
    assert "365 periods a year" in md and "Not 252" not in md
    assert res["periods_per_year"] == 365 and res["cagr"] is not None
    lo, hi = res["sharpe_ci95_annual_bootstrap"]
    assert lo < res["sharpe_annual"] < hi
    assert json.loads((tmp_path / "o.json").read_text())["n_returns"] == 800


# ----------------------------------------------------------------------------- network demos
@pytest.mark.network
def test_btc_5m_free_sample_domain_check_1_8(capsys):
    qs = pytest.importorskip("quantstats")
    res = metrics.main(["--source", "aperiodic", "--sample", "btc-5m", "--bootstrap", "0"])
    capsys.readouterr()
    df = qsio.fetch_aperiodic("ohlcv", sample="btc-5m")
    r = df.set_index("time")["close"].pct_change().dropna()
    default = qs.stats.sharpe(r)
    print(f"BTC 5m May 2025 buy and hold (ohlcv close): Sharpe {res['sharpe_annual']:.2f} at 105,120 vs "
          f"{default:.2f} at quantstats' default 252; vol {res['volatility_annual']:.0%} vs "
          f"{qs.stats.volatility(r):.1%}; one-month CAGR if annualised {qs.stats.cagr(r, periods=105120):.0%}; "
          f"95% CI [{res['sharpe_ci95_annual'][0]:.2f}, {res['sharpe_ci95_annual'][1]:.2f}]; "
          f"PSR {res['psr_vs_0']:.3f}; MinTRL {res['min_trl_days']:.0f} days")
    assert [round(x, 2) for x in res["sharpe_ci95_annual"]] == [-3.24, 10.21]
    assert round(res["psr_vs_0"], 3) == 0.845 and round(res["min_trl_days"]) == 81
    assert res["periods_per_year"] == 105120 and res["cagr"] is None
    assert round(res["sharpe_annual"], 2) == 3.48 and round(default, 2) == 0.17
    assert round(res["volatility_annual"], 2) == 0.37 and round(qs.stats.volatility(r), 3) == 0.018
    assert round(qs.stats.cagr(r, periods=105120), 2) == 2.41
    # domain.md 1.8 used derivative_price.last_price: 3.47
    lp = qsio.fetch_aperiodic("derivative_price", sample="btc-5m").set_index("time")["last_price"].pct_change().dropna()
    print(f"same on derivative_price.last_price (domain check 1.8): {qs.stats.sharpe(lp, periods=105120):.2f}")
    assert round(qs.stats.sharpe(lp, periods=105120), 2) == 3.47


@pytest.mark.network
def test_nvda_1h_weekend_vol_split(capsys):
    res = metrics.main(["--source", "aperiodic", "--sample", "nvda-1h", "--split-weekend", "--bootstrap", "0"])
    capsys.readouterr()
    b = res["by_session"]
    print(f"NVDA perp 1h July 2026: weekday vol {b['weekday_vol_annual']:.0%}, weekend "
          f"{b['weekend_vol_annual']:.0%}, ratio {b['weekend_to_weekday_vol']:.2f}")
    assert res["periods_per_year"] == 8760
    assert round(b["weekend_to_weekday_vol"], 2) == 0.23


# ----------------------------------------------------------------------------- regressions
def test_drawdown_peak_is_the_last_high_before_the_trough():
    # equity 1, 1.1, 1.0, 1.1, 0.88: the max drawdown runs from the SECOND 1.1 (index 3)
    dd = metrics.drawdowns(np.array([0.1, -0.1 / 1.1, 0.1, -0.2]))
    assert dd["max_drawdown"] == pytest.approx(-0.2) and (dd["peak_index"], dd["trough_index"]) == (3, 4)


def test_missing_equity_levels_keep_the_move_across_the_gap(tmp_path, capsys):
    t = pd.date_range("2024-01-01", periods=400, freq="D", tz="UTC")
    eq = np.cumprod(1 + np.random.default_rng(0).normal(0.001, 0.01, 400))
    eq[100:105] = np.nan
    f = tmp_path / "eq.csv"
    pd.DataFrame({"time": t, "equity": eq}).to_csv(f, index=False)
    res = metrics.main(["--input", str(f), "--equity-col", "equity", "--bootstrap", "0", "--no-library-check"])
    capsys.readouterr()
    assert res["total_return"] == pytest.approx(eq[-1] / eq[0] - 1, rel=1e-12)  # was 2 returns short
    assert res["n_returns"] == 394


def test_constant_short_unsorted_and_epoch_inputs_fail_cleanly(tmp_path, capsys):
    t = pd.date_range("2024-01-01", periods=400, freq="D", tz="UTC")
    f = tmp_path / "flat.csv"
    pd.DataFrame({"time": t, "ret": np.zeros(400)}).to_csv(f, index=False)
    res = metrics.main(["--input", str(f), "--bootstrap", "100"])  # crashed in the library check
    assert any("do not vary" in w for w in res["warnings"])
    f5 = tmp_path / "five.csv"
    pd.DataFrame({"time": t[:5], "ret": [0.01, -0.02, 0.01, 0.0, 0.03]}).to_csv(f5, index=False)
    res = metrics.main(["--input", str(f5)])  # the bootstrap raised on fewer than 11 rows
    assert "sharpe_ci95_annual_bootstrap" not in res and any("bootstrap" in w for w in res["warnings"])
    fu = tmp_path / "unsorted.csv"
    pd.DataFrame({"time": t[::-1], "ret": np.zeros(400)}).to_csv(fu, index=False)
    with pytest.raises(SystemExit, match="sorted"):
        metrics.main(["--input", str(fu)])
    ns = pd.Series(pd.to_datetime(np.arange(100) * 300, utc=True))  # epoch seconds read as ns
    with pytest.raises(SystemExit, match="epoch"):
        metrics.resolve_periods(ns)
    with pytest.raises(SystemExit, match="not an interval"):
        metrics.resolve_periods(None, interval="daily")
    capsys.readouterr()


def test_weekly_bars_are_52_on_either_calendar():
    t = pd.Series(pd.date_range("2020-01-03", periods=200, freq="W-FRI", tz="UTC"))
    got = [metrics.resolve_periods(t, calendar=c)[0] for c in ("24/7", "equity")]
    print("weekly bars, periods a year (24/7, equity):", got, "| monthly:",
          metrics.resolve_periods(pd.Series(pd.date_range("2015-01-31", periods=24, freq="ME", tz="UTC")))[0])
    assert got == [52, 52]  # equity was 252 / 7 = 36


# ----------------------------------------------------------------------------- regressions (round 2)
def test_newey_west_sharpe_se_is_mertens_at_lag_0_and_covers_autocorrelated_returns():
    from scipy.signal import lfilter
    rng = np.random.default_rng(2)
    x = rng.standard_t(5, 1000) * 0.01 + 0.002
    d = x - x.mean()
    s = math.sqrt((d ** 2).mean())
    sr, g3, g4 = x.mean() / s, (d ** 3).mean() / s ** 3, (d ** 4).mean() / s ** 4
    assert metrics.sharpe_se_hac(x, 0) == pytest.approx(math.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / 1000), rel=1e-12)
    rho, T, reps, mu = 0.5, 600, 1000, 0.1
    cover = {"iid": 0, "newey_west": 0}
    for _ in range(reps):
        y = mu + lfilter([1.0], [1.0, -rho], rng.normal(0, math.sqrt(1 - rho ** 2), T + 200))[200:]
        est = y.mean() / y.std(ddof=1)
        cover["iid"] += abs(est - mu) <= 1.959964 * metrics.sharpe_se(est, T)
        cover["newey_west"] += abs(est - mu) <= 1.959964 * metrics.sharpe_se_hac(y, metrics.newey_west_lags(T))
    got = {k: f"{v / reps:.0%}" for k, v in cover.items()}
    print(f"95% Sharpe interval coverage, AR(1) 0.5, T = {T}, {reps} samples:", got)
    assert got == {"iid": "75%", "newey_west": "90%"}  # SKILL.md quotes both


def test_lo_adjusted_sharpe_gets_an_interval_on_its_own_scale():
    """The bootstrap interval was for the sqrt(q)-scaled Sharpe, yet SKILL.md said to quote it with
    the Lo-adjusted point: 0.90 beside [0.48, 2.37] on the smoothed monthly fund."""
    from scipy.signal import lfilter
    rng = np.random.default_rng(11)
    r = 0.006 + lfilter([1.0], [1.0, -0.5], rng.normal(0, 0.02, 120)) * np.sqrt(0.75)
    res = metrics.compute(r, 12, bootstrap=1000, seed=0)
    pt, nw, bs = res["sharpe_annual_lo"], res["sharpe_ci95_annual_lo"], res["sharpe_ci95_annual_lo_bootstrap"]
    print(f"smoothed monthly: Lo-adjusted {pt:.2f}, Newey-West [{nw[0]:.2f}, {nw[1]:.2f}], bootstrap "
          f"[{bs[0]:.2f}, {bs[1]:.2f}]; sqrt(12) bootstrap {[round(x, 2) for x in res['sharpe_ci95_annual_bootstrap']]}; "
          f"MinTRL {res['min_trl_days']:.0f} days, Newey-West {res['min_trl_days_hac']:.0f}")
    assert nw[0] < pt < nw[1] and bs[0] < pt < bs[1]
    scale = res["lo_eta"] / math.sqrt(12)
    assert bs == pytest.approx([x * scale for x in res["sharpe_ci95_annual_bootstrap"]], rel=1e-12)
    assert res["min_trl_days_hac"] > 2 * res["min_trl_days"] and res["psr_vs_0_hac"] < res["psr_vs_0"]
    md = metrics.markdown(dict(res, warnings=[]), "x", "12")
    assert "Newey-West" in md.split("Sharpe, Lo-adjusted")[1].split("\n")[0]


def test_cagr_and_time_under_water_take_the_dates_when_bars_are_missing():
    rng = np.random.default_rng(4)
    t = pd.date_range("2024-01-01", periods=731, freq="D", tz="UTC")
    r = rng.normal(0.0008, 0.01, 731)
    keep = np.ones(731, bool)
    keep[100:200] = False  # the strategy was off for 100 days and the log has no rows for them
    full = metrics.compute(np.where(keep, r, 0.0), 365, times=pd.Series(t), interval_seconds=86400)
    gappy = metrics.compute(r[keep], 365, times=pd.Series(t[keep]), interval_seconds=86400)
    rows = (1 + gappy["total_return"]) ** (365 / keep.sum()) - 1
    print(f"CAGR, 731 days with 100 missing: {gappy['cagr']:.4%} (dates), {full['cagr']:.4%} (zero-filled), "
          f"{rows:.4%} (counting rows)")
    assert gappy["cagr"] == pytest.approx(full["cagr"], rel=1e-12) and rows > gappy["cagr"] + 0.01
    # a loss before 26 missing days, recovered after them: 29 calendar days under water, not 3
    days = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-30", "2024-01-31"], utc=True))
    res = metrics.compute(np.array([0.01, -0.1, 0.0, 0.2, 0.0]), 365, times=days, interval_seconds=86400)
    assert res["longest_underwater_periods"] == 3 and res["longest_underwater_days"] == pytest.approx(29.0)
    assert res["cagr"] is None


def test_percent_returns_under_one_are_flagged():
    r = np.clip(np.random.default_rng(1).normal(0.05, 0.3, 365), -0.95, 0.95)  # 0.3 meaning 0.3%
    res = metrics.compute(r, 365)
    assert any("percent" in w for w in res["warnings"])
    assert not any("percent" in w for w in metrics.compute(r / 100, 365)["warnings"])


def test_ljung_box_from_the_fft_autocorrelations_matches_statsmodels():
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import acf
    rng = np.random.default_rng(3)
    for x in (rng.normal(0, 1, 500), np.convolve(rng.normal(0, 1, 2000), [1, 0.3], "same")):
        lags = metrics.newey_west_lags(len(x))
        want = float(acorr_ljungbox(x, lags=[lags])["lb_pvalue"].iloc[0])
        assert metrics.ljung_box_p(acf(x, nlags=lags, fft=True)[1:], len(x)) == pytest.approx(want, rel=1e-9, abs=1e-300)


def test_row_date_mismatch_says_which_way():
    """Fewer rows than the dates span is gaps; more rows is a calendar with extra bars (here every
    weekday on a 252-day calendar, holidays kept). Either way CAGR takes its years from the dates."""
    rng = np.random.default_rng(0)
    gappy = pd.Series(pd.date_range("2024-01-01", periods=400, freq="1D", tz="UTC")).iloc[::2]
    res = metrics.compute(rng.normal(0, 0.01, len(gappy)), 365, times=gappy.reset_index(drop=True),
                          interval_seconds=86400)
    assert any("missing" in w for w in res["warnings"])
    wk = pd.Series(pd.bdate_range("2022-01-03", "2024-12-31", tz="UTC"))
    res = metrics.compute(rng.normal(0, 0.01, len(wk)), 252, times=wk, interval_seconds=86400)
    msg = [w for w in res["warnings"] if "span" in w]
    assert msg and "more bars than the calendar allows" in msg[0] and "missing" not in msg[0]
