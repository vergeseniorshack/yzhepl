# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Known-answer tests for pairs-mean-reversion (coint_test.py, half_life.py, spread_backtest.py).

Offline: seeded simulations with planted answers (domain checks 1.13 and 1.14, argument order,
Johansen size, look-ahead in the hedge ratio, next-bar fills, both-leg fees). Network: BTC perp
last price vs index price on Aperiodic's free sample (check 1.7). Run with `pytest -s` to see the
printed numbers that SKILL.md quotes.
"""
from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller, coint

import coint_test as ct
import half_life as hl
import spread_backtest as sb


def test_adf_critical_values_on_residuals_double_false_positives():
    """1.13: 1000 pairs of independent random walks, n = 500."""
    rng = np.random.default_rng(0)
    cv = coint(np.cumsum(rng.normal(size=500)), np.cumsum(rng.normal(size=500)))[2]
    adf_cv = adfuller(np.cumsum(rng.normal(size=500)), **ct.ADF_KW)[4]["5%"]   # same draws as the original script
    rej_naive = rej_eg = 0
    for _ in range(1000):
        x = np.cumsum(rng.normal(size=500))
        y = np.cumsum(rng.normal(size=500))
        rej_naive += ct.naive_adf_on_residuals(y, x, maxlag=1, autolag=None)["t"] < -2.867
        rej_eg += ct.eg_rejects(ct.engle_granger(y, x, maxlag=1, autolag=None), 0.05)
    print("EG 5% critical value", round(cv[1], 2), "ADF 5% critical value", round(adf_cv, 2),
          "| false positives: ADF critical values",
          rej_naive / 1000, "MacKinnon", rej_eg / 1000)
    assert round(cv[1], 2) == -3.35 and round(adf_cv, 2) == -2.87
    assert rej_naive / 1000 == pytest.approx(0.156, abs=0.002) and rej_naive / 1000 > 0.12
    assert 0.03 <= rej_eg / 1000 <= 0.07 and rej_eg / 1000 == pytest.approx(0.045, abs=0.002)


def test_ar1_half_life_bias_and_kendall_correction():
    """1.14: phi 0.95 (true half-life 13.5 bars), n = 250, 4000 paths."""
    rng = np.random.default_rng(0)
    phi, est = 0.95, []
    for _ in range(4000):
        z = np.zeros(251)
        eps = rng.normal(size=251)
        for i in range(1, 251):
            z[i] = phi * z[i - 1] + eps[i]
        est.append(hl.ar1(z)["phi"])
    est = np.array(est)
    naive = np.median([hl.half_life(p) for p in est])
    corr = np.median([hl.half_life(hl.kendall(p, 250)) for p in est])
    true = hl.half_life(phi)
    print("mean phi-hat", round(est.mean(), 3), "| true HL", round(true, 1), "median naive HL",
          round(naive, 1), f"({naive / true - 1:.0%})", "| median Kendall-corrected HL", round(corr, 1))
    assert round(est.mean(), 3) == 0.932 or round(est.mean(), 3) == 0.933
    assert naive == pytest.approx(10.6, abs=0.5)                       # 21% too short
    assert round(naive / true - 1, 2) == -0.22 or round(naive / true - 1, 2) == -0.21
    assert abs(corr / true - 1) < 0.10                                 # corrected within 10%
    assert round(corr, 1) == 14.0                                      # the number SKILL.md quotes


def test_argument_order_changes_the_answer():
    """A truly cointegrated pair (noise in y) that only one EG direction finds. It used to be
    called "fragile" (trust the larger p-value, 0.34); Pz, the same both ways, settles it."""
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(size=500))
    y = 0.5 * x + rng.normal(size=500) * 3
    r = ct.pair_report(y, x, 0.05, None, "aic")
    rev = ct.pair_report(x, y, 0.05, None, "aic")["phillips_ouliaris_pz"]
    print("noisy cointegrated pair: p(y on x)", round(r["eg_a_on_b"]["p"], 4),
          "p(x on y)", round(r["eg_b_on_a"]["p"], 2), "Pz p", round(r["phillips_ouliaris_pz"]["p"], 4),
          "->", r["verdict"])
    assert r["eg_a_on_b"]["p"] < 1e-3 and round(r["eg_b_on_a"]["p"], 2) == 0.34
    assert round(r["phillips_ouliaris_pz"]["p"], 3) == 0.0
    assert abs(rev["stat"] - r["phillips_ouliaris_pz"]["stat"]) < 1e-9 * rev["stat"]   # direction-free
    assert r["verdict"].startswith("cointegrated (one direction")


def _ar1_noise(rng, n, phi, sd):
    from scipy.signal import lfilter
    return lfilter([1.0], [1.0, -phi], rng.normal(0, sd, n))


def test_direction_rule_size_and_power():
    """Both directions, or one direction plus Pz. On independent walks the rule keeps its size;
    on a cointegrated pair with a noisy leg it finds what "both directions" misses (lag 1)."""
    def run(gen, reps, seed):
        rng = np.random.default_rng(seed)
        both = either = rule = 0
        for _ in range(reps):
            y, x = gen(rng)
            r = ct.pair_report(y, x, 0.05, 1, None)
            rej = (ct.eg_rejects(r["eg_a_on_b"], 0.05), ct.eg_rejects(r["eg_b_on_a"], 0.05))
            both += all(rej)
            either += any(rej)
            rule += r["verdict"].startswith("cointegrated")
        return both / reps, either / reps, rule / reps
    h0 = run(lambda g: (np.cumsum(g.normal(size=500)), np.cumsum(g.normal(size=500))), 500, 0)
    h1 = run(lambda g: (lambda x: (0.5 * x + _ar1_noise(g, 500, 0.9, 3), x))(np.cumsum(g.normal(size=500))),
             300, 1)
    print(f"independent walks, n=500: both directions {h0[0]:.1%}, either {h0[1]:.1%}, rule {h0[2]:.1%} | "
          f"y = 0.5x + AR(1) 0.9 noise sd 3: both {h1[0]:.1%}, rule {h1[2]:.1%}")
    assert round(h0[0], 3) == 0.014 and round(h0[1], 3) == 0.074 and round(h0[2], 3) == 0.034   # SKILL.md
    assert round(h1[0], 3) == 0.343 and h1[2] == 1.0                                            # SKILL.md


def test_eg_p_value_is_asymptotic_and_the_critical_value_decides():
    """statsmodels coint's p-value is MacKinnon's 1994 asymptotic surface; its critical values are
    MacKinnon's 2010 finite-sample ones. In short samples the p-value rejects too often."""
    from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
    rng = np.random.default_rng(0)
    x, y = np.cumsum(rng.normal(size=60)), np.cumsum(rng.normal(size=60))
    e = ct.engle_granger(y, x)
    assert e["p"] == mackinnonp(e["t"], regression="c", N=2)                      # asymptotic
    assert np.allclose(e["crit_1_5_10"], mackinnoncrit(N=2, regression="c", nobs=59))
    assert mackinnoncrit(N=2, regression="c", nobs=59)[1] < mackinnoncrit(N=2, regression="c", nobs=np.inf)[1]
    reps, by_p, by_cv = 1000, 0, 0
    for _ in range(reps):
        x, y = np.cumsum(rng.normal(size=50)), np.cumsum(rng.normal(size=50))
        e = ct.engle_granger(y, x)
        by_p += e["p"] < 0.05
        by_cv += ct.eg_rejects(e, 0.05)
    print(f"independent walks, n=50, AIC lags: asymptotic p rejects {by_p / reps:.1%}, finite-sample "
          f"critical value {by_cv / reps:.1%}")
    assert round(by_p / reps, 3) == 0.097 and round(by_cv / reps, 3) == 0.078   # coint_test.py prints these
    # a case where they disagree: the verdict follows the critical value
    t_mid = (mackinnoncrit(N=2, regression="c", nobs=49)[1] + mackinnoncrit(N=2, regression="c", nobs=np.inf)[1]) / 2
    fake = {"t": t_mid, "p": float(mackinnonp(t_mid, regression="c", N=2)),
            "crit_1_5_10": list(mackinnoncrit(N=2, regression="c", nobs=49))}
    assert fake["p"] < 0.05 and not ct.eg_rejects(fake, 0.05) and ct.eg_rejects(fake, 0.10)


def test_short_sample_warning_quotes_the_measured_rates(tmp_path, capsys):
    rng = np.random.default_rng(1)
    p = _csv(tmp_path, "s.csv", A=np.exp(np.cumsum(rng.normal(0, .01, 60))), B=np.exp(np.cumsum(rng.normal(0, .01, 60))))
    ct.main(["--input", p, "--a", "A", "--b", "B"])
    out = capsys.readouterr().out
    assert "Under 100 bars" in out and "7.8%" in out and "9.7%" in out
    ct.main(["--input", p, "--screen"])
    assert "9.7% of pairs" in capsys.readouterr().out


def test_bonferroni_decides_the_verdict(tmp_path, capsys):
    """--n-tested used to print a Bonferroni p of 1.0 under a bold 'cointegrated' verdict."""
    rng = np.random.default_rng(12)
    n = 400
    x = np.cumsum(rng.normal(0, 0.01, n))
    y = x + _ar1_noise(rng, n, 0.93, 0.006)
    p = _csv(tmp_path, "w.csv", A=100 * np.exp(y), B=100 * np.exp(x))
    one = ct.pair_report(y, x, 0.05, None, "aic")
    many = ct.pair_report(y, x, 0.05, None, "aic", n_tested=435)
    assert one["verdict"].startswith("cointegrated (both")
    assert many["verdict"].startswith("not cointegrated after Bonferroni over 435") and many["p_bonferroni"] == 1.0
    ct.main(["--input", p, "--a", "A", "--b", "B", "--n-tested", "435"])
    assert "**Verdict at 5%: not cointegrated after Bonferroni over 435 pairs" in capsys.readouterr().out


def test_johansen_two_series_over_rejects_at_n500():
    rng = np.random.default_rng(0)
    rej = 0
    for _ in range(500):
        a, b = np.cumsum(rng.normal(size=500)), np.cumsum(rng.normal(size=500))
        rej += ct.johansen(np.c_[a, b])["rank"] > 0
    print("Johansen trace (constant, 1 lag) false positives, independent walks n=500:", rej / 500)
    assert rej / 500 == pytest.approx(0.106, abs=0.002)


def test_johansen_over_rejection_is_the_constant_not_the_sample_size():
    """statsmodels' det_order=0 is an unrestricted constant: its critical values assume prices
    that drift. Driftless walks over-reject at n = 5000 as at n = 500; drifting ones do not. Pz,
    the basket check coint_test.py prints beside it, keeps its size on driftless walks."""
    rng = np.random.default_rng(0)
    joh = pz = 0
    for _ in range(1000):
        a, b = np.cumsum(rng.normal(size=5000)), np.cumsum(rng.normal(size=5000))
        joh += ct.johansen(np.c_[a, b])["rank"] > 0
        pz += ct.phillips_ouliaris_pz(np.c_[a, b])["p"] < 0.05
    rng = np.random.default_rng(0)
    drift = 0
    for _ in range(500):
        a, b = np.cumsum(rng.normal(size=5000) + 0.05), np.cumsum(rng.normal(size=5000) - 0.05)
        drift += ct.johansen(np.c_[a, b])["rank"] > 0
    print(f"Johansen false positives at n=5000: driftless {joh / 1000:.1%}, drift 0.05 sd a bar "
          f"{drift / 500:.1%}; Pz on the driftless walks {pz / 1000:.1%}")
    assert round(joh / 1000, 3) == 0.110 and round(drift / 500, 3) == 0.050       # SKILL.md
    assert 0.03 < pz / 1000 < 0.07


def test_johansen_finds_one_relation_in_a_planted_basket():
    rng = np.random.default_rng(3)
    x1, x2 = np.cumsum(rng.normal(size=1000)), np.cumsum(rng.normal(size=1000))
    u = np.zeros(1000)
    for t in range(1, 1000):
        u[t] = 0.8 * u[t - 1] + rng.normal()
    y = 0.6 * x1 + 0.4 * x2 + u
    j = ct.johansen(np.c_[y, x1, x2])
    assert j["rank"] == 1
    assert j["first_vector_normalised"][1] == pytest.approx(-0.6, abs=0.05)
    assert j["first_vector_normalised"][2] == pytest.approx(-0.4, abs=0.05)


def test_screen_reports_n_and_bh_kills_chance_pairs():
    rng = np.random.default_rng(11)
    df = pd.DataFrame({f"P{i}": np.cumsum(rng.normal(size=400)) for i in range(30)})
    tab = ct.screen(df, list(df.columns), 0.05, 1, None)
    raw, bh = int((tab["p_pair"] < 0.05).sum()), int((tab["p_bh"] < 0.05).sum())
    both = int(((tab["p_a_on_b"] < 0.05) & (tab["p_b_on_a"] < 0.05)).sum())
    print("30 independent walks: pairs", len(tab), "raw rejections", raw, "both directions", both,
          "after BH", bh)
    assert len(tab) == 435 and raw == 19 and both == 8 and bh == 0   # SKILL.md: 19 (8), 0 after BH


def test_planted_pair_recovers_beta_and_half_life():
    rng = np.random.default_rng(2)
    n = 2000
    x = np.cumsum(rng.normal(0, 0.01, n))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.95 * u[t - 1] + rng.normal(0, 0.005)
    y = 1.5 * x + u
    r = ct.pair_report(y, x, 0.05, None, "aic")
    f = hl.ar1(y - r["eg_a_on_b"]["beta"] * x)
    hlc = hl.half_life(hl.kendall(f["phi"], f["n"]))
    assert r["verdict"].startswith("cointegrated")
    assert r["eg_a_on_b"]["beta"] == pytest.approx(1.5, abs=0.02)
    assert hlc == pytest.approx(13.5, rel=0.25)


def _walks(seed, n=3000):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    a = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), idx)
    b = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), idx)
    return a, b


def test_full_sample_hedge_ratio_manufactures_a_sharpe():
    full, trail = [], []
    for seed in range(40):
        a, b = _walks(seed)
        full.append(sb.stats(sb.backtest(a, b, 500, 2, 0.5, hedge="full-sample")["net"], 8760)["sharpe_annual"])
        trail.append(sb.stats(sb.backtest(a, b, 500, 2, 0.5)["net"].iloc[500:], 8760)["sharpe_annual"])
    print("40 independent walk pairs, no costs: full-sample mean Sharpe", round(np.mean(full), 1),
          f"(positive in {np.mean(np.array(full) > 0):.1%})", "| trailing", round(np.mean(trail), 2))
    assert np.mean(full) > 2.5 and np.mean(np.array(full) > 0) > 0.9
    assert abs(np.mean(trail)) < 0.6
    assert round(np.mean(full), 1) == 3.2 and np.mean(np.array(full) > 0) == 0.975   # SKILL.md
    assert round(np.mean(trail), 2) == -0.25


def test_no_look_ahead_truncation_and_next_bar_fill():
    a, b = _walks(4, 1500)
    full = sb.backtest(a, b, 300, 1.5, 0.3)
    cut = sb.backtest(a.iloc[:1000], b.iloc[:1000], 300, 1.5, 0.3)
    cols = ["z", "pos", "h_a", "h_b", "gross"]
    pd.testing.assert_frame_equal(full[cols].iloc[:1000], cut[cols])        # future bars change nothing
    t = int(np.flatnonzero(full["pos"].values != 0)[0])                      # first decision
    assert full["h_a"].iloc[t] == 0 and full["h_a"].iloc[t + 1] != 0         # filled on the NEXT bar
    assert full["gross"].iloc[t + 1] == 0 and full["gross"].iloc[t + 2] != 0 # earns from the bar after
    with pytest.raises(ValueError):
        sb.backtest(a, b, 300, delay=0)


def test_fees_are_charged_on_both_legs():
    a, b = _walks(4, 1500)
    gross = sb.backtest(a, b, 300, 1.5, 0.3, fee_bps=0)
    net = sb.backtest(a, b, 300, 1.5, 0.3, fee_bps=10)
    traded = gross["h_a"].diff().abs().fillna(0).sum() + gross["h_b"].diff().abs().fillna(0).sum()
    assert net["cost"].sum() == pytest.approx(10 / 1e4 * traded)
    assert gross["h_b"].diff().abs().sum() > 0                               # leg b trades too


def test_no_global_warning_filter_and_no_statsmodels_future_warning():
    """coint_test used to install a process-wide 'ignore FutureWarning' filter on import and hid
    the adfuller result_object notice; now it asks for the tuple explicitly."""
    with warnings.catch_warnings():
        warnings.resetwarnings()
        importlib.reload(ct)
        assert not any(f[0] == "ignore" and f[2] in (FutureWarning, Warning) for f in warnings.filters)
        warnings.simplefilter("error")
        rng = np.random.default_rng(1)
        x, y = np.cumsum(rng.normal(size=300)), np.cumsum(rng.normal(size=300))
        ct.naive_adf_on_residuals(y, x)
        ct.pair_report(y, x, 0.05, None, "aic")
        ct.johansen(np.c_[y, x])                                      # ComplexWarning handled inside


def _csv(tmp_path, name, **cols):
    n = len(next(iter(cols.values())))
    df = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"), **cols})
    p = tmp_path / name
    df.to_csv(p, index=False)
    return str(p)


def test_cli_inputs_fail_with_a_message(tmp_path):
    rng = np.random.default_rng(0)
    a, b = 100 * np.exp(np.cumsum(rng.normal(0, .01, 300))), 50 * np.exp(np.cumsum(rng.normal(0, .01, 300)))
    good, tiny = _csv(tmp_path, "g.csv", A=a, B=b), _csv(tmp_path, "t.csv", A=a[:5], B=b[:5])
    flat = _csv(tmp_path, "f.csv", A=a, B=np.full(300, 5.0))
    notime = tmp_path / "n.csv"
    pd.DataFrame({"A": a, "B": b}).to_csv(notime, index=False)
    cases = [
        (ct.main, ["--input", good, "--a", "A"], "both --a and --b"),
        (ct.main, ["--input", good, "--cols", "A"], "at least two"),
        (ct.main, ["--input", tiny, "--a", "A", "--b", "B"], "at least 20"),
        (ct.main, ["--input", flat, "--a", "A", "--b", "B"], "constant"),
        (hl.main, ["--input", good, "--a", "A", "--b", "Q"], "not found"),
        (hl.main, ["--input", str(notime), "--col", "A", "--formation-end", "2026-01-05"], "time column"),
        (hl.main, ["--input", tiny, "--col", "A"], "too few"),
        (hl.main, ["--input", flat, "--col", "B"], "constant"),
        (sb.main, ["--input", str(notime), "--a", "A", "--b", "B", "--window", "50"], "time column"),
        (sb.main, ["--input", tiny, "--a", "A", "--b", "B", "--window", "50"], "--window"),
        (sb.main, ["--input", good, "--a", "A", "--b", "B", "--window", "50", "--oos-start", "soon"], "not a time"),
        (ct.main, ["--input", good, "--a", "A", "--b", "B", "--formation-end", "soon"], "not a time"),
        (ct.main, ["--input", good, "--a", "A", "--b", "B", "--n-tested", "0"], "at least 1"),
        (hl.main, ["--input", good, "--col", "A", "--formation-end", "soon"], "not a time"),
    ]
    for fn, argv, msg in cases:
        with pytest.raises(SystemExit) as e:
            fn(argv)
        assert msg in str(e.value), (argv, e.value)


def test_basket_cli_prints_johansen_pz_and_a_verdict(tmp_path, capsys):
    rng = np.random.default_rng(3)
    x1, x2 = np.cumsum(rng.normal(0, .01, 1000)), np.cumsum(rng.normal(0, .01, 1000))
    y = 0.6 * x1 + 0.4 * x2 + _ar1_noise(rng, 1000, 0.8, 0.01)
    p = _csv(tmp_path, "b.csv", Y=np.exp(y), X1=np.exp(x1), X2=np.exp(x2))
    assert ct.phillips_ouliaris_pz(np.c_[y, x1, x2])["p"] < 0.01
    ct.main(["--input", p, "--cols", "Y", "X1", "X2"])
    out = capsys.readouterr().out
    assert "Johansen rank at 5%: 1" in out and "Phillips-Ouliaris Pz" in out
    assert "**Verdict at 5%: cointegrated (Johansen and Pz both reject).**" in out
    w = np.cumsum(rng.normal(0, .01, (1000, 3)), axis=0)
    p = _csv(tmp_path, "w.csv", A=np.exp(w[:, 0]), B=np.exp(w[:, 1]), C=np.exp(w[:, 2]))
    ct.main(["--input", p, "--cols", "A", "B", "C", "--alpha", "0.1"])
    assert "10% critical" in capsys.readouterr().out


def test_bootstrap_matches_the_plain_recursion_and_is_fast():
    """The AR(1) recursion runs in scipy's lfilter; the draws and the interval are unchanged."""
    import math
    import time

    def loop_interval(phi, sd, n, reps, seed):
        rng = np.random.default_rng(seed)
        hls = np.empty(reps)
        for i in range(reps):
            e = rng.normal(0, sd, n + 1)
            z = np.empty(n + 1)
            z[0] = e[0] / math.sqrt(1 - phi ** 2)
            for t in range(1, n + 1):
                z[t] = phi * z[t - 1] + e[t]
            hls[i] = hl.half_life(hl.kendall(hl.ar1(z)["phi"], n))
        return tuple(np.percentile(hls, [5, 95]))
    assert np.allclose(hl.bootstrap_interval(0.95, 1.0, 250, 200, 3), loop_interval(0.95, 1.0, 250, 200, 3),
                       rtol=1e-12, atol=0)
    t0 = time.perf_counter()
    hl.bootstrap_interval(0.95, 1.0, 100_000, 20, 0)
    assert time.perf_counter() - t0 < 5


def test_half_life_under_one_bar_says_so(tmp_path, capsys):
    rng = np.random.default_rng(0)
    p = _csv(tmp_path, "s.csv", S=_ar1_noise(rng, 2000, 0.3, 1.0))
    hl.main(["--input", p, "--col", "S", "--reps", "0"])
    assert "Under one bar" in capsys.readouterr().out


def test_bootstrap_interval_keeps_infinite_half_lives():
    """Replications that do not mean-revert have an infinite half-life; the interval used to come
    back NaN (numpy interpolates inf - inf)."""
    lo, hi = hl.bootstrap_interval(0.99, 1.0, 60, reps=300, seed=0)
    assert np.isfinite(lo) and hi == np.inf


def test_backtest_calendar_flag(tmp_path, capsys):
    a, b = _walks(4, 800)
    p = tmp_path / "d.csv"
    pd.DataFrame({"time": a.index, "A": a.values, "B": b.values}).to_csv(p, index=False)
    sb.main(["--input", str(p), "--a", "A", "--b", "B", "--window", "200", "--interval", "1d",
             "--calendar", "equity"])
    assert "252 bars a year (equity)" in capsys.readouterr().out


@pytest.mark.network
def test_btc_last_vs_index_positive_control():
    """1.7: the perp's last price and its index must cointegrate."""
    import qsio
    dp = qsio.fetch_aperiodic("derivative_price", sample="btc-5m")
    la, li = np.log(dp["last_price"].values), np.log(dp["index_price"].values)
    r = ct.pair_report(la, li, 0.05, None, "aic")
    f = hl.ar1((la - li) * 1e4)
    minutes = hl.half_life(hl.kendall(f["phi"], f["n"])) * 5
    print("BTC last vs index: EG t", round(r["eg_a_on_b"]["t"], 1), "p", r["eg_a_on_b"]["p"],
          "beta", round(r["eg_a_on_b"]["beta"], 4), "AR1", round(f["phi"], 2),
          "half-life", round(minutes, 1), "min")
    assert r["eg_a_on_b"]["p"] < 0.01 and round(r["eg_a_on_b"]["t"], 1) == -9.8
    assert abs(r["eg_a_on_b"]["beta"] - 1) < 0.005 and round(r["eg_a_on_b"]["beta"], 4) == 1.0007
    assert minutes < 10 and round(minutes, 1) == 3.2


# ------------------------------------------------- the eval cases' data: their expected outcomes

from pathlib import Path  # noqa: E402

EVALS = Path(__file__).resolve().parents[1] / "plugins" / "quant-stat-arb" / "evals"


def test_eval_trap_pair_fails_eg_but_passes_naive_adf():
    df = pd.read_csv(EVALS / "pairs-mean-reversion--eg-critical-values" / "data" / "prices.csv")
    a, b = np.log(df["A"].values), np.log(df["B"].values)
    r = ct.pair_report(a, b, 0.05, None, "aic")
    f = hl.ar1(a - r["eg_a_on_b"]["beta"] * b)
    print("trap pair: corr of log levels", round(r["corr_of_levels"], 3), "| EG p A~B",
          round(r["eg_a_on_b"]["p"], 3), "B~A", round(r["eg_b_on_a"]["p"], 3), "t", round(r["eg_a_on_b"]["t"], 2),
          "| naive ADF p", round(r["naive_adf_on_residuals"]["p_wrong"], 3),
          "| OLS half-life", round(hl.half_life(f["phi"]), 1), "corrected",
          round(hl.half_life(hl.kendall(f["phi"], f["n"])), 1))
    assert r["corr_of_levels"] > 0.8                                     # correlation above 0.8
    assert r["verdict"] == "not cointegrated"
    assert round(r["eg_a_on_b"]["p"], 3) == 0.098 and round(r["eg_b_on_a"]["p"], 3) == 0.211
    assert r["naive_adf_on_residuals"]["p_wrong"] < 0.05                 # the wrong test says yes


def test_eval_screen_has_raw_hits_and_none_after_bh():
    df = pd.read_csv(EVALS / "pairs-mean-reversion--screen-30" / "data" / "universe_1h.csv")
    cols = [c for c in df.columns if c != "time"]
    tab = ct.screen(np.log(df[cols]), cols, 0.05, None, "aic")
    best = tab.iloc[0]
    print("eval universe: pairs", len(tab), "raw", int((tab["p_pair"] < 0.05).sum()), "BH",
          int((tab["p_bh"] < 0.05).sum()), "best", best["a"], best["b"], round(best["p_pair"], 4),
          "BH-adjusted", round(best["p_bh"], 2))
    assert len(tab) == 435 and int((tab["p_bh"] < 0.05).sum()) == 0
    # the grader: P10/P26 on the skill's rule, P13/P18 on the larger EG p alone; BH 0.55 or more
    assert (best["a"], best["b"]) == ("P10", "P26") and abs(best["p_bh"] - 0.5497) < 1e-3
    p_eg = np.maximum(tab["p_a_on_b"], tab["p_b_on_a"])
    eg_best = tab.loc[p_eg.idxmin()]
    assert (eg_best["a"], eg_best["b"]) == ("P13", "P18") and ct.bh_adjust(p_eg.to_numpy()).min() > 0.9


def test_eval_spread_half_life():
    df = pd.read_csv(EVALS / "pairs-mean-reversion--half-life-bias" / "data" / "spread_1h.csv")
    f = hl.ar1(df["spread"].values)
    naive, corr = hl.half_life(f["phi"]), hl.half_life(hl.kendall(f["phi"], f["n"]))
    lo, hi = hl.bootstrap_interval(hl.kendall(f["phi"], f["n"]), f["sd"], f["n"], 1000, 0)
    print("eval spread: OLS half-life", round(naive, 1), "h; corrected", round(corr, 1), "h; 90% interval",
          round(lo, 1), "to", round(hi, 1))
    assert round(naive, 1) == 10.2 and round(corr, 1) == 13.5 and lo < 10.2 < 13.5 < hi


def _eg_cases(seed=0):
    """Pairs of every kind the screen meets: cointegrated, independent walks, slow (phi 0.97) and
    near-unit-root AR(2) spreads; short and long samples."""
    rng = np.random.default_rng(seed)
    for n in (25, 60, 400, 2000):
        for kind in range(4):
            x = np.cumsum(rng.normal(size=n))
            if kind == 0:
                y = 0.5 * x + rng.normal(size=n)
            elif kind == 1:
                y = np.cumsum(rng.normal(size=n))
            else:
                e, u = np.zeros(n), rng.normal(size=n)
                for i in range(2, n):
                    e[i] = 0.97 * e[i - 1] + u[i] if kind == 2 else 1.2 * e[i - 1] - 0.25 * e[i - 2] + u[i]
                y = 2 * x + e
            yield y, x


@pytest.mark.parametrize("maxlag,autolag", [(None, "aic"), (None, "bic"), (3, None), (5, "aic")])
def test_fast_engle_granger_is_statsmodels_coint(maxlag, autolag):
    """engle_granger computes coint from one QR (about 50x faster); every case agrees with
    statsmodels' own coint: the same lag, statistic and p-value to 1e-9, the same critical values."""
    n_fast = 0
    for y, x in _eg_cases():
        fast = ct._coint_fast(y, x, "c", maxlag, autolag)
        t, p, cv = coint(y, x, trend="c", maxlag=maxlag, autolag=autolag)
        if fast is None:
            continue
        n_fast += 1
        assert abs(fast[0] - t) < 1e-9 * max(1, abs(t)) and abs(fast[1] - p) < 1e-9
        assert list(fast[2]) == list(cv)
    assert n_fast == 16


def test_fast_engle_granger_leaves_edge_cases_to_statsmodels():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.normal(size=300))
    assert ct._coint_fast(2 * x + 1, x, "c", None, "aic") is None          # exactly collinear legs
    assert ct._coint_fast(0.5 * x + rng.normal(size=300), x, "c", None, "t-stat") is None
    assert ct._coint_fast(0.5 * x + rng.normal(size=300), x, "ct", None, "aic") is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eg = ct.engle_granger(2 * x + 1, x)                                  # statsmodels decides
    assert eg["t"] == -np.inf and abs(eg["beta"] - 2) < 1e-9


def test_screen_uses_the_pair_rule():
    """p_pair is the single-pair rule's p: a pair one direction and Pz reject is kept."""
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"A": np.cumsum(rng.normal(size=500))})
    df["B"] = df["A"] + rng.normal(0, 3, 500)          # a true pair with a noisy leg
    df["C"] = np.cumsum(rng.normal(size=500))
    tab = ct.screen(df, ["A", "B", "C"], 0.05, None, "aic")
    for r in tab.itertuples():
        lo, hi = sorted((r.p_a_on_b, r.p_b_on_a))
        assert abs(r.p_pair - max(lo, min(hi, r.p_pz))) < 1e-15
