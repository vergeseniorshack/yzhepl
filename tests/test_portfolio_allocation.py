"""Known answers for portfolio-allocation (scripts/allocate.py, scripts/vol_target.py).

HRP: the paper's Examples 1-2 (d and d-tilde) to 4 decimals; its Exhibit 7 (HRP and IVP weights,
condition number) reproduced from Appendix A.3's generator; the paper's getQuasiDiag equals
scipy's leaves_list; how far the 'direct' variant and skfolio's default sit from the paper, on the
paper's own example and on research check 1.12's factor example; skfolio reproduces the paper
when given the distance of distances; a diagonal covariance gives inverse variance.
ERC: risk contributions equal to 1e-8. Rolling weights use past data only (truncation test).
Vol targeting: realised vol near target on a seeded GARCH(1,1) path and on a regime switch;
weights unchanged when the future is truncated; a same-bar estimator flatters the result; 252 on
24/7 data overshoots the target.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.cluster.hierarchy as sch

import allocate
import vol_target

EXHIBIT7_HRP = np.array([7.00, 7.59, 10.84, 19.03, 9.72, 10.19, 6.62, 9.10, 7.12, 12.79])
EXHIBIT7_IVP = np.array([10.36, 10.28, 10.36, 10.25, 10.31, 9.74, 9.80, 9.65, 9.64, 9.61])


def paper_data() -> pd.DataFrame:
    """Lopez de Prado (2016) Appendix A.3 generateData(10000, 5, 5, .25). The paper draws the five
    parents with Python 2's random.randint; Exhibit 5 names them (series 6 perturbs 3, 7 perturbs
    1, 8 perturbs 5, 9 and 10 perturb 2), so the 0-based columns are [2, 0, 4, 1, 1]. The numpy
    draws are the legacy RandomState stream, unchanged since."""
    np.random.seed(12345)
    x = np.random.normal(0, 1, size=(10000, 5))
    cols = [2, 0, 4, 1, 1]
    y = x[:, cols] + np.random.normal(0, 0.25, size=(10000, len(cols)))
    return pd.DataFrame(np.append(x, y, axis=1), columns=range(1, 11))


def test_paper_examples_1_and_2_distance_and_distance_of_distances():
    rho = np.array([[1, .7, .2], [.7, 1, -.2], [.2, -.2, 1]])
    d = allocate.correlation_distance(rho)
    from scipy.spatial.distance import pdist, squareform
    dt = squareform(pdist(d))
    assert np.round(d, 4).tolist() == [[0, .3873, .6325], [.3873, 0, .7746], [.6325, .7746, 0]]
    assert np.round(dt, 4).tolist() == [[0, .5659, .9747], [.5659, 0, 1.1225], [.9747, 1.1225, 0]]
    print("paper Example 2 d-tilde reproduced:", np.round(dt[0], 4).tolist())


def test_paper_exhibit_7_reproduced():
    x = paper_data()
    cov, corr = x.cov().to_numpy(), x.corr().to_numpy()
    w, order = allocate.hrp(cov, corr, "ldp2016")
    ivp = allocate.inverse_variance(cov)
    gap = np.abs(w * 100 - EXHIBIT7_HRP).max()
    gap_ivp = np.abs(ivp * 100 - EXHIBIT7_IVP).max()
    cond = np.linalg.cond(cov)
    assert gap < 0.005 and gap_ivp < 0.005            # the exhibit rounds to 0.01 pp
    assert round(cond, 4) == 150.9324                 # "condition number ... only 150.9324"
    assert [i + 1 for i in order] == [9, 2, 10, 1, 7, 3, 6, 4, 5, 8]
    print(f"Exhibit 7: HRP max gap {gap:.4f} pp, IVP max gap {gap_ivp:.4f} pp, condition number "
          f"{cond:.4f}; order {[i + 1 for i in order]}")


def test_quasi_diag_port_equals_leaves_list():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(3, 25))
        z = sch.linkage(rng.normal(size=(n, 4)), "single")
        assert allocate.quasi_diag(z) == [int(i) for i in sch.leaves_list(z)]


def test_variants_differ_on_the_papers_own_example():
    x = paper_data()
    cov, corr = x.cov().to_numpy(), x.corr().to_numpy()
    w_direct, _ = allocate.hrp(cov, corr, "direct")
    gap_direct = np.abs(w_direct * 100 - EXHIBIT7_HRP).max()
    assert gap_direct > 5
    print(f"paper example: 'direct' variant (clustering on d) differs from Exhibit 7 by up to "
          f"{gap_direct:.2f} pp")


def _skfolio_single_no_olo(distance=None):
    from skfolio import RiskMeasure
    from skfolio.cluster import HierarchicalClustering, LinkageMethod
    from skfolio.distance import PearsonDistance
    from skfolio.optimization import HierarchicalRiskParity
    from skfolio.seriation import HierarchicalSeriation
    return HierarchicalRiskParity(
        risk_measure=RiskMeasure.VARIANCE, distance_estimator=distance or PearsonDistance(),
        seriation_estimator=HierarchicalSeriation(
            hierarchical_clustering_estimator=HierarchicalClustering(linkage_method=LinkageMethod.SINGLE),
            optimal_ordering=False))


def _paper_distance():
    from scipy.spatial.distance import pdist, squareform
    from skfolio.distance import PearsonDistance

    class PaperDistance(PearsonDistance):
        """Pearson distance, then the Euclidean distance between its columns (the paper's d-tilde)."""
        def fit(self, X, y=None):
            super().fit(X)
            self.distance_ = squareform(pdist(self.distance_))
            return self
    return PaperDistance()


def test_skfolio_variants_against_the_paper():
    pytest.importorskip("skfolio")
    from skfolio.optimization import HierarchicalRiskParity
    warnings.simplefilter("ignore")
    x = paper_data()
    cov, corr = x.cov().to_numpy(), x.corr().to_numpy()
    w_paper, _ = allocate.hrp(cov, corr, "ldp2016")
    w_direct, _ = allocate.hrp(cov, corr, "direct")
    d = HierarchicalRiskParity().fit(x.to_numpy()).weights_
    s = _skfolio_single_no_olo().fit(x.to_numpy()).weights_
    p = _skfolio_single_no_olo(_paper_distance()).fit(x.to_numpy()).weights_
    gap_default = np.abs(d * 100 - EXHIBIT7_HRP).max()
    gap_single = np.abs(s * 100 - EXHIBIT7_HRP).max()
    assert np.abs(s - w_direct).max() < 1e-12        # skfolio single/Pearson/variance/no-OLO = 'direct'
    assert np.abs(p - w_paper).max() < 1e-12         # ... and = the paper with d-tilde
    assert round(gap_default, 2) == 7.45 and round(gap_single, 2) == 7.83          # SKILL.md
    print(f"paper example vs Exhibit 7: skfolio default up to {gap_default:.2f} pp, skfolio "
          f"single/Pearson/variance/no-OLO up to {gap_single:.2f} pp (= 'direct' to "
          f"{np.abs(s - w_direct).max():.0e}), skfolio with d-tilde = paper to {np.abs(p - w_paper).max():.0e}")


def test_check_1_12_factor_example():
    """Research check 1.12's 10-asset factor example: its 'reference' clustered on d (our 'direct')."""
    pytest.importorskip("skfolio")
    from skfolio.optimization import HierarchicalRiskParity
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    rng.normal(0, 1, (200000, 8))                     # consume the draws 1.12 used first
    rng.uniform(0.01, 0.05, 8)
    F = rng.normal(size=(2000, 3))
    B = rng.normal(size=(3, 10))
    ret = pd.DataFrame(F @ B * 0.01 + rng.normal(size=(2000, 10)) * 0.01 * rng.uniform(0.5, 2, 10))
    cov, corr = ret.cov().to_numpy(), ret.corr().to_numpy()
    w_direct, _ = allocate.hrp(cov, corr, "direct")
    w_paper, _ = allocate.hrp(cov, corr, "ldp2016")
    d = HierarchicalRiskParity().fit(ret.to_numpy()).weights_
    s = _skfolio_single_no_olo().fit(ret.to_numpy()).weights_
    print(f"1.12 factor example: skfolio default vs 'direct' up to {np.abs(d - w_direct).max() * 100:.2f} pp; "
          f"skfolio single/no-OLO vs 'direct' {np.abs(s - w_direct).max():.0e}; 'direct' vs the paper's "
          f"d-tilde up to {np.abs(w_direct - w_paper).max() * 100:.2f} pp")
    assert np.abs(s - w_direct).max() < 1e-12
    assert round(np.abs(d - w_direct).max() * 100, 2) == 10.40                       # SKILL.md
    assert round(np.abs(w_direct - w_paper).max() * 100, 2) == 11.77                 # SKILL.md


def test_pyportfolioopt_hrp_reads_a_name_scipy_no_longer_has():
    """SKILL.md: PyPortfolioOpt's HRPOpt.optimize checks linkage_method against
    scipy.cluster.hierarchy._LINKAGE_METHODS (still so in PyPortfolioOpt 1.6.0). Older scipy
    (1.14, requirements.txt's lower bound) still has the name; the pinned scipy does not."""
    if hasattr(sch, "_LINKAGE_METHODS"):
        pytest.skip("this scipy still has _LINKAGE_METHODS")
    assert not hasattr(sch, "_LINKAGE_METHODS")


def test_diagonal_covariance_gives_inverse_variance():
    rng = np.random.default_rng(1)
    var = rng.uniform(0.0001, 0.0025, 9)
    cov = np.diag(var)
    for variant in ("ldp2016", "direct"):
        w, _ = allocate.hrp(cov, np.eye(9), variant)
        gap = np.abs(w - allocate.inverse_variance(cov)).max()
        assert gap < 1e-12
    print(f"diagonal covariance: HRP = inverse variance to {gap:.0e}")


def test_erc_risk_contributions_equal():
    rng = np.random.default_rng(2)
    worst = 0.0
    for n in (3, 10, 30):
        a = rng.normal(size=(n, n))
        vols = rng.uniform(0.1, 1.0, n)
        c = allocate.corr_from_cov(a @ a.T + np.eye(n) * n)
        cov = c * np.outer(vols, vols)
        w = allocate.erc(cov)
        rc = allocate.risk_contributions(w, cov)
        worst = max(worst, float(np.abs(rc - 1 / n).max()))
        assert np.all(w > 0) and abs(w.sum() - 1) < 1e-12
    assert worst < 1e-8
    print(f"ERC: max |risk contribution - 1/n| = {worst:.1e}")


def test_erc_refuses_a_singular_covariance(tmp_path):
    """C = -(A + B) / 2 exactly: the long-only mix (1, 1, 2) / 4 has zero variance, so no ERC
    portfolio exists. erc() used to return that mix, 25/25/50, as "ERC" with risk shares of 1e14."""
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.01, (500, 2))
    R = np.c_[a, -(a[:, 0] + a[:, 1]) / 2]
    with pytest.raises(ValueError, match="did not converge"):
        allocate.erc(np.cov(R, rowvar=False))
    p = tmp_path / "s.csv"
    t = pd.date_range("2026-01-01", periods=500, freq="1h", tz="UTC")
    pd.DataFrame(R, index=t, columns=list("ABC")).rename_axis("time").reset_index().to_csv(p, index=False)
    with pytest.raises(SystemExit, match="erc: ERC did not converge"):
        allocate.main(["--input", str(p), "--interval", "1h", "--methods", "erc"])
    # fewer rows than assets in a rolling window: refused before it can happen
    R = pd.DataFrame(rng.normal(0, 0.01, (300, 40)), index=pd.date_range("2026-01-01", periods=300, freq="1D", tz="UTC"))
    with pytest.raises(SystemExit, match="needs at least 80 rows"):
        allocate.rolling(R, "erc", 30, 30, "sample", "ldp2016", 0.0)
    assert len(allocate.rolling(R, "erc", 30, 30, "ledoit-wolf", "ldp2016", 0.0)["weights"]) == 9


def test_few_rows_refused_for_sample_but_allowed_for_ledoit_wolf(tmp_path):
    """The message said "use --cov ledoit-wolf", and then refused ledoit-wolf with the same message."""
    rng = np.random.default_rng(0)
    t = pd.date_range("2026-01-01", periods=30, freq="1D", tz="UTC")
    p = tmp_path / "few.csv"
    pd.DataFrame(rng.normal(0, 0.03, (30, 20)), index=t).add_prefix("C").rename_axis("time").reset_index().to_csv(p, index=False)
    with pytest.raises(SystemExit, match="ledoit-wolf"):
        allocate.main(["--input", str(p), "--interval", "1d"])
    out = tmp_path / "o.json"
    allocate.main(["--input", str(p), "--interval", "1d", "--cov", "ledoit-wolf", "--methods", "erc,hrp",
                   "--json", str(out)])
    res = json.loads(out.read_text())
    assert res["ledoit_wolf_shrinkage"] > 0.5 and abs(sum(res["weights"]["erc"].values()) - 1) < 1e-12


def test_price_panel_without_prices_flag_is_refused(tmp_path):
    """A wide price panel read as returns gave SOL 96% by 'inverse vol' (price variance)."""
    rng = np.random.default_rng(0)
    t = pd.date_range("2026-01-01", periods=500, freq="1h", tz="UTC")
    px = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.01, (500, 3)), axis=0)) * [60000, 3000, 150],
                      index=t, columns=["BTC", "ETH", "SOL"]).rename_axis("time")
    p = tmp_path / "px.csv"
    px.reset_index().to_csv(p, index=False)
    with pytest.raises(SystemExit, match="look like prices"):
        allocate.main(["--input", str(p), "--interval", "1h"])
    with pytest.raises(SystemExit, match="choose from"):
        allocate.main(["--input", str(p), "--interval", "1h", "--prices", "--methods", "erc,hrpp"])
    out = tmp_path / "o.json"
    allocate.main(["--input", str(p), "--interval", "1h", "--prices", "--methods", "ivol", "--json", str(out)])
    assert max(json.loads(out.read_text())["weights"]["ivol"].values()) < 0.6


def test_rolling_weights_use_past_only(tmp_path):
    rng = np.random.default_rng(3)
    t = pd.date_range("2026-07-01", periods=600, freq="1h", tz="UTC")
    R = pd.DataFrame(rng.normal(0, 0.01, (600, 4)) * [1, 2, 3, 4], index=t, columns=list("ABCD"))
    full = allocate.rolling(R, "hrp", 200, 50, "sample", "ldp2016", 0.0)
    cut = allocate.rolling(R.iloc[:401], "hrp", 200, 50, "sample", "ldp2016", 0.0)
    for (ta, wa), (tb, wb) in zip(full["weights"], cut["weights"]):
        assert ta == tb and np.allclose(wa, wb, atol=0, rtol=0)
    assert full["returns"].index[0] == t[200]


# ---------------------------------------------------------------- vol targeting
def garch_path(n=60000, seed=4, omega=2e-7, alpha=0.08, beta=0.9):
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    h = omega / (1 - alpha - beta)
    for i in range(n):
        r[i] = np.sqrt(h) * rng.standard_t(6) / np.sqrt(6 / 4)
        h = omega + alpha * r[i] ** 2 + beta * h
    return pd.Series(r, index=pd.date_range("2020-01-01", periods=n, freq="1h", tz="UTC"))


def test_vol_target_hits_target_on_garch_and_regime_paths():
    ppy = 8760.0
    r = garch_path()
    res = vol_target.run(r, 0.20, ppy, vol_target.halflife_bars("2d", "1h"), cap=10, band=0, cost_bps=0)
    rng = np.random.default_rng(5)
    reg = pd.Series(np.r_[rng.normal(0, 0.004, 20000), rng.normal(0, 0.012, 20000)],
                    index=pd.date_range("2020-01-01", periods=40000, freq="1h", tz="UTC"))
    res2 = vol_target.run(reg, 0.20, ppy, vol_target.halflife_bars("2d", "1h"), cap=10, band=0, cost_bps=0)
    assert abs(res["ratio"] - 1) < 0.10 and abs(res2["ratio"] - 1) < 0.10
    print(f"GARCH(1,1) t(6) hourly path: realised {res['realised_vol']:.2%} for a 20% target "
          f"(underlying {res['underlying_vol']:.1%}); regime switch x3: realised {res2['realised_vol']:.2%}")


def test_vol_target_truncation_and_same_bar_lookahead():
    r = garch_path(n=20000, seed=6)
    hl = vol_target.halflife_bars("1d", "1h")
    w_full = vol_target.target_weights(r, 0.2, 8760, hl, 10)
    w_cut = vol_target.target_weights(r.iloc[:12000], 0.2, 8760, hl, 10)
    assert np.array_equal(w_full.iloc[:12000].to_numpy(), w_cut.to_numpy(), equal_nan=True)
    # a planted drift with crash bars: the same-bar estimator scales the crash bar down after the fact
    rng = np.random.default_rng(7)
    x = rng.normal(0.0002, 0.004, 20000)
    x[rng.choice(20000, 40, replace=False)] = -0.06
    s = pd.Series(x, index=r.index)
    past = vol_target.run(s, 0.2, 8760, hl, 10, 0, 0)
    same = vol_target.run(s, 0.2, 8760, hl, 10, 0, 0, same_bar=True)
    assert same["sharpe"] > past["sharpe"] + 0.3 and same["worst_bar_scaled"] > past["worst_bar_scaled"]
    print(f"planted crashes: same-bar estimator Sharpe {same['sharpe']:.2f} and worst bar "
          f"{same['worst_bar_scaled']:.2%} vs past-only Sharpe {past['sharpe']:.2f} and worst bar "
          f"{past['worst_bar_scaled']:.2%}")


def test_252_on_daily_24_7_data_overshoots():
    rng = np.random.default_rng(8)
    r = pd.Series(rng.normal(0, 0.03, 20000), index=pd.date_range("2000-01-01", periods=20000, freq="1D", tz="UTC"))
    hl = vol_target.halflife_bars("30d", "1d")
    wrong = vol_target.run(r, 0.20, 252, hl, 10, 0, 0)        # per-bar target from 252
    measured = wrong["scaled"].std(ddof=1) * np.sqrt(365)       # what the year actually holds
    assert abs(measured / 0.20 - np.sqrt(365 / 252)) < 0.03
    print(f"252 on 24/7 daily bars: a 20% target delivers {measured:.2%} a year "
          f"(sqrt(365/252) = {np.sqrt(365 / 252):.4f})")


def test_cli_one_shot_and_rolling(tmp_path):
    x = paper_data()
    x.index = pd.date_range("2026-01-01", periods=len(x), freq="1h", tz="UTC")
    p = tmp_path / "r.csv"
    x.rename(columns=lambda c: f"A{c}").rename_axis("time").reset_index().to_csv(p, index=False)
    out = tmp_path / "o.json"
    allocate.main(["--input", str(p), "--interval", "1h", "--json", str(out), "--compare-skfolio"])
    w = json.loads(out.read_text())["weights"]["hrp"]
    assert abs(w["A4"] - 0.1903) < 5e-5
    allocate.main(["--input", str(p), "--interval", "1h", "--lookback", "2000", "--rebalance", "500",
                   "--methods", "ivp,erc,hrp", "--json", str(out)])
    assert set(json.loads(out.read_text())["rolling"]) == {"ivp", "erc", "hrp"}


def test_halflife_parsing_has_no_pandas_deprecation():
    """pd.Timedelta('7d') warns (pandas 3 deprecates lower-case 'd' and 'w'); parse_duration
    upper-cases them. Bad input is a message, not a traceback."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert vol_target.halflife_bars("7d", "1h") == 168
        assert vol_target.halflife_bars("2w", "1d") == 14
        assert vol_target.halflife_bars("36h", "1h") == 36
        assert vol_target.halflife_bars("1.5d", "1h") == 36
    for bad in ("7x", "0d", "-1d"):
        with pytest.raises(SystemExit):
            vol_target.halflife_bars(bad, "1h")


def test_vol_target_charges_the_first_position():
    """The move from flat to the first weight is a trade; it used to cost nothing."""
    r = garch_path(n=3000, seed=9)
    res = vol_target.run(r, 0.2, 8760, 24, 10, 0, cost_bps=10)
    w = res["weights"]
    first = w.first_valid_index()
    turn = w.fillna(0).diff().abs().fillna(0)
    assert turn[first] == w[first] > 0
    # each later trade brings the drifted exposure back to target: e (1 + r) / (1 + e r) -> w
    e = res["held"]
    drifted = (e * (1 + r) / (1 + e * r)).shift(1).fillna(0.0)
    trades = (e - drifted).abs()
    assert trades[first] == w[first] and np.allclose(e[w.notna()], w[w.notna()])
    assert res["turnover_per_year"] == pytest.approx(trades.loc[res["scaled"].index].sum() / res["bars"] * 8760)
    assert res["scaled"][first] == pytest.approx(w[first] * r[first] - w[first] * 10 / 1e4)


def _five_minute_path(n=60000, seed=12):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.0015, n) * np.sqrt(rng.gamma(4, 1 / 4, n))
    return pd.Series(r, index=pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC"))


def test_vol_target_turnover_counts_the_drift_and_the_band_holds_it():
    """Between bars the price moves the exposure off target; trading back is turnover. It used to
    count only changes of the target, and the band only skipped target changes while the drift was
    rebalanced for free."""
    import qsio
    r = _five_minute_path()
    ppy, hlb = qsio.periods_per_year("5m"), vol_target.halflife_bars("7d", "5m")
    full = vol_target.run(r, 0.2, ppy, hlb, 2, 0.0, 5)
    band = vol_target.run(r, 0.2, ppy, hlb, 2, 0.1, 5)
    w = full["weights"].fillna(0.0)
    target_only = w.diff().abs().fillna(w.abs()).loc[full["scaled"].index].sum() / full["bars"] * ppy
    print(f"5m bars, 7d half-life, 20% target: turnover {full['turnover_per_year']:.1f}x a year with the "
          f"trades back to target, {target_only:.1f}x from target changes alone; band 0.1: "
          f"{band['turnover_per_year']:.1f}x, realised vol {band['realised_vol']:.2%} (no band "
          f"{full['realised_vol']:.2%})")
    assert round(full["turnover_per_year"], 1) == 30.9 and round(target_only, 1) == 8.6       # SKILL.md
    assert round(band["turnover_per_year"], 1) == 1.1                                         # SKILL.md
    assert round(band["realised_vol"], 4) == 0.2044 and round(full["realised_vol"], 4) == 0.2001
    # inside the band nothing trades and the held exposure is the drifted one
    e = band["held"]
    drifted = (e * (1 + r) / (1 + e * r)).shift(1).fillna(0.0)
    idle = (e - drifted).abs() < 1e-15
    assert idle[band["scaled"].index].mean() > 0.99
    assert (np.abs(band["weights"] - drifted)[~idle & band["weights"].notna()].iloc[1:]
            >= 0.1 * drifted.abs()[~idle & band["weights"].notna()].iloc[1:] - 1e-12).all()


def test_vol_target_cli_checks(tmp_path):
    t = pd.date_range("2026-01-01", periods=500, freq="1h", tz="UTC")
    p = tmp_path / "b.csv"
    pd.DataFrame({"time": t, "close": 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, .01, 500)))}
                 ).to_csv(p, index=False)
    for argv, msg in ((["--interval", "1d"], "apart"), (["--interval", "1h", "--ret-col", "ret"], "no 'ret'"),
                      (["--interval", "1h", "--time-col", "ts"], "time column"),
                      (["--interval", "1h", "--window", "1"], "--window")):
        with pytest.raises(SystemExit) as e:
            vol_target.main(["--input", str(p), "--target", "0.2"] + argv)
        assert msg in str(e.value), (argv, e.value)


def _panel(n=400, seed=10):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(rng.normal(0, 0.01, (n, 3)) * [1, 2, 3], index=t, columns=list("XYZ")).rename_axis("time")


def test_long_panel_loads_and_matches_wide(tmp_path):
    """A long (time, asset, ret) panel repeats each timestamp per asset; qsio.load_table rejects
    that as duplicates, so the documented long format used to fail."""
    wide = _panel()
    pw, pl, pc = tmp_path / "w.csv", tmp_path / "l.csv", tmp_path / "c.csv"
    wide.reset_index().to_csv(pw, index=False)
    long = wide.stack().rename("ret").reset_index().rename(columns={"level_1": "asset"})
    long.to_csv(pl, index=False)
    px = (1 + wide).cumprod() * 100
    px.stack().rename("close").reset_index().rename(columns={"level_1": "asset"}).to_csv(pc, index=False)
    outs = []
    for path in (pw, pl, pc):
        o = tmp_path / "o.json"
        allocate.main(["--input", str(path), "--interval", "1h", "--methods", "ivp,hrp", "--json", str(o)])
        outs.append(json.loads(o.read_text()))
    assert outs[0]["weights"] == outs[1]["weights"]
    assert outs[2]["rows"] == outs[0]["rows"] - 1                      # prices: one return fewer
    long.iloc[[0]].pipe(lambda d: pd.concat([long, d])).to_csv(pl, index=False)
    with pytest.raises(SystemExit, match="duplicated"):
        allocate.main(["--input", str(pl), "--interval", "1h"])


def test_allocate_input_checks(tmp_path):
    wide = _panel()
    wide["Z"] = 0.0
    p = tmp_path / "z.csv"
    wide.reset_index().to_csv(p, index=False)
    with pytest.raises(SystemExit, match="zero-variance"):
        allocate.main(["--input", str(p), "--interval", "1h"])
    R = _panel(300)
    for lookback, every in ((300, 1), (1, 1), (100, 0)):
        with pytest.raises(SystemExit, match="lookback"):
            allocate.rolling(R, "hrp", lookback, every, "sample", "ldp2016", 0.0)
    R.iloc[150:260, 0] = 0.0                                             # a stale asset in one window
    with pytest.raises(SystemExit, match="zero variance"):
        allocate.rolling(R, "ivp", 100, 10, "sample", "ldp2016", 0.0)


@pytest.mark.network
def test_vol_target_free_samples(tmp_path):
    out = tmp_path / "v.json"
    vol_target.main(["--source", "aperiodic", "--sample", "btc-5m", "--target", "0.20", "--json", str(out)])
    b = json.loads(out.read_text())
    vol_target.main(["--source", "aperiodic", "--sample", "nvda-1h", "--target", "0.20", "--halflife", "3d",
                     "--json", str(out)])
    n = json.loads(out.read_text())
    assert abs(b["ratio"] - 1) < 0.15 and abs(n["ratio"] - 1) < 0.25
    print(f"free samples, 20% target: BTC 5m May 2025 realised {b['realised_vol']:.2%} (underlying "
          f"{b['underlying_vol']:.2%}, {b['periods_per_year']:,.0f} periods a year); NVDA 1h July 2026 "
          f"realised {n['realised_vol']:.2%} (underlying {n['underlying_vol']:.2%})")
