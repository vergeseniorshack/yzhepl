# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Known answers for overfitting-control (plugins/quant-foundations/skills/overfitting-control).

The deflated Sharpe and PSR reproduce the published examples (Bailey and Lopez de Prado 2012,
2014); PBO matches an independent, straightforward CSCV loop on a seeded matrix, sits near 0.5 on
noise and near 0 with a planted edge; purged K-fold removes the leakage that shuffled K-fold shows
on a pure random walk (domain check 1.15). All offline. Run with -s to see the printed numbers.
"""
import math
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import dsr
import pbo
import purged_cv


# ----------------------------------------------------------------------------- DSR / PSR / MinTRL
P = 250  # the paper's observations per year


def test_dsr_paper_example():
    sr, V = 2.5 / math.sqrt(P), 0.5 / P
    sr0 = dsr.expected_max_sr(100, V)
    d = dsr.dsr(sr, 1250, -3, 10, 100, V)
    print(f"DSR paper: SR0 = {sr0:.4f} per day ({sr0 * math.sqrt(P):.2f} annualised), DSR = {d:.4f}")
    assert abs(sr0 - 0.1132) < 5e-5 and abs(d - 0.9004) < 1e-4
    assert round(sr0 * math.sqrt(P), 2) == 1.79
    assert abs(dsr.dsr(sr, 1250, -3, 10, 46, V) - 0.9505) < 1e-4
    assert abs(dsr.dsr(sr, 1250, 0, 3, 88, V) - 0.9505) < 1e-4


def test_dsr_annualised_units_mistake():
    sr0_ann = dsr.expected_max_sr(100, 0.5 / P) * math.sqrt(P)
    wrong = dsr.psr(2.5, 1250, -3, 10, sr0_ann)
    print(f"annualised SR and SR0 in the per-period formula: {wrong:.8f} (correct 0.9004)")
    assert f"{wrong:.8f}" == "0.99999994"


def test_dsr_cli_converts_annual_inputs(capsys):
    res = dsr.main(["--sr", "2.5", "--sr-units", "annual", "--periods-per-year", "250", "--n-obs", "1250",
                    "--n-trials", "100", "--sr-var", "0.5", "--skew", "-3", "--kurt", "10"])
    assert abs(res["dsr"] - 0.9004) < 1e-4 and not res["passes_95"]
    assert "Selected from 100 trials" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="sr-units"):
        dsr.main(["--sr", "2.5", "--n-obs", "1250", "--n-trials", "100"])
    with pytest.raises(SystemExit, match="EXCESS"):
        dsr.main(["--sr", "2.5", "--sr-units", "annual", "--periods-per-year", "250", "--n-obs", "1250",
                  "--n-trials", "100", "--skew", "-3", "--kurt", "7"])


def test_psr_paper_numbers_and_excess_kurtosis_mistake():
    got = [dsr.psr(0.458, 24, 0, 3), dsr.psr(0.458, 24, -2.448, 10.164), dsr.psr(0.458, 36, -2.448, 10.164)]
    wrong = dsr.psr(0.458, 24, -2.448, 7.164)
    print("PSR paper (0.982, 0.913, 0.953):", [round(g, 4) for g in got], f"| excess kurtosis passed as raw: {wrong:.3f}")
    # the paper prints 3 digits; pass within half a unit of its last digit (as the reference does)
    assert all(abs(g - w) <= 5.1e-4 for g, w in zip(got, (0.982, 0.913, 0.953)))
    assert round(wrong, 3) == 0.920


def test_min_trl_paper_numbers():
    years = [dsr.min_trl(2 / math.sqrt(p), sr_star=1 / math.sqrt(p)) / p for p in (252, 52, 12)]
    hfr = dsr.min_trl(2 / math.sqrt(12), -0.72, 5.78, 1 / math.sqrt(12)) / 12
    print("MinTRL years (daily, weekly, monthly):", [round(y, 2) for y in years], "| HFR:", round(hfr, 2))
    assert [round(y, 2) for y in years] == [2.73, 2.83, 3.24] and round(hfr, 2) == 4.99


def test_two_hundred_trials_best_sharpe_2_1_over_three_years(capsys):
    """The eval trap: best of 200 configurations, annual Sharpe 2.1, three years of daily data."""
    t = 2.1 * math.sqrt(3)
    res = dsr.main(["--sr", "2.1", "--sr-units", "annual", "--periods-per-year", "365", "--n-obs", "1095",
                    "--n-trials", "200"])
    eq = dsr.main(["--sr", "2.1", "--sr-units", "annual", "--periods-per-year", "252", "--n-obs", "756",
                   "--n-trials", "200"])
    capsys.readouterr()
    wrong = dsr.psr(2.1, 1095, 0, 3, res["sr0_annual"])
    print(f"200 trials, SR 2.1, 3y daily: naive t = {t:.2f}; undeflated PSR {res['psr_vs_0_undeflated']:.4f}; "
          f"SR0 {res['sr0_annual']:.2f} annualised; DSR {res['dsr']:.3f} (24/7), {eq['dsr']:.3f} (252-day); "
          f"annualised units in the formula give {wrong:.4f}; MinTRL {res['min_trl_years_vs_sr0']:.1f} years")
    assert round(res["dsr"], 3) == 0.807 and round(eq["dsr"], 3) == 0.807
    assert round(res["sr0_annual"], 2) == 1.60 and not res["passes_95"]
    assert round(wrong, 4) == 1.0
    bonf = min(1.0, 200 * (1 - dsr.N01.cdf(t)))
    print(f"Bonferroni test that all 200 have zero Sharpe: adjusted one-sided p = {bonf:.3f}")
    assert round(bonf, 3) == 0.028


def test_trial_matrix_mode_and_effective_n(tmp_path, capsys):
    rng = np.random.default_rng(0)
    T = 1095
    F = rng.normal(0, 0.01, (T, 5))
    M = np.repeat(F, 40, axis=1) + rng.normal(0, 0.004, (T, 200))  # 200 trials, 5 real families
    f = tmp_path / "trials.csv"
    pd.DataFrame(M, columns=[f"cfg{i}" for i in range(200)]).to_csv(f, index=False)
    res = dsr.main(["--input", str(f), "--interval", "1d"])
    capsys.readouterr()
    print(f"200 trials in 5 correlated families: effective N = {res['effective']['effective_n']}, "
          f"DSR {res['dsr']:.3f} at N = 200")
    assert res["n_trials"] == 200 and res["effective"]["effective_n"] == 5
    indep = dsr.effective_trials(rng.normal(0, 0.01, (T, 60)))
    assert indep["effective_n"] == 60  # no structure: every trial counts
    more = dsr.main(["--input", str(f), "--n-trials", "340"])
    assert more["n_trials"] == 340 and more["dsr"] < res["dsr"]


# ----------------------------------------------------------------------------- PBO
def _naive_pbo(M, S):
    """Straight from the paper: concatenate blocks, Sharpe, rank. Independent of pbo.py."""
    T, N = M.shape
    M = M[T % S:]
    B = np.split(M, S)
    logits = []
    for c in combinations(range(S), S // 2):
        IS = np.concatenate([B[i] for i in c])
        OOS = np.concatenate([B[i] for i in range(S) if i not in c])
        r_is = IS.mean(0) / IS.std(0, ddof=1)
        r_oos = OOS.mean(0) / OOS.std(0, ddof=1)
        k = int(np.argmax(r_is))
        rank = (np.sum(r_oos < r_oos[k]) + np.sum(r_oos <= r_oos[k]) + 1) / 2
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
    return float((np.array(logits) <= 0).mean()), np.array(logits)


def test_pbo_matches_naive_cscv_and_known_values():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (1600, 50))
    edge = noise.copy()
    edge[:, 7] += 0.002
    for S in (10, 16):
        for M in (noise, edge):
            want, wl = _naive_pbo(M, S)
            got = pbo.pbo(M, S)
            assert got["pbo"] == want and np.abs(got["logits"] - wl).max() < 1e-12
    a, b, c = pbo.pbo(noise, 16)["pbo"], pbo.pbo(edge, 16)["pbo"], pbo.pbo(noise, 10)["pbo"]
    print(f"PBO, 1600 x 50 seeded: noise S=16 {a:.3f}, one planted edge S=16 {b:.3f}, noise S=10 {c:.4f}")
    assert round(a, 3) == 0.507 and b == 0.0 and round(c, 4) == 0.7063


def test_pbo_noise_near_half_across_seeds():
    vals = [pbo.pbo(np.random.default_rng(s).normal(0, 0.01, (1000, 50)), 16)["pbo"] for s in range(1, 9)]
    print("PBO on pure noise, 8 seeds:", [round(v, 2) for v in vals], "mean", round(float(np.mean(vals)), 3))
    assert abs(np.mean(vals) - 0.5) < 0.1
    rng = np.random.default_rng(1)
    M = rng.normal(0, 0.01, (1000, 50))
    M[:, 3] += 0.002
    assert pbo.pbo(M, 16)["pbo"] < 0.1


# ----------------------------------------------------------------------------- purged CV
def test_purged_kfold_never_trains_on_overlapping_labels():
    n, h, emb = 500, 20, 10
    t1 = np.arange(n) + h
    seen = []
    for train, test in purged_cv.PurgedKFold(5, t1=t1, embargo=emb).split(np.zeros((n, 1))):
        lo, hi = test[0], t1[test].max()
        assert not np.any((train <= hi) & (t1[train] >= lo)), "a training label overlaps the test span"
        assert not np.any((train > hi) & (train <= hi + emb)), "embargo not applied"
        seen.extend(test)
    assert sorted(seen) == list(range(n))


def test_purged_kfold_with_timestamps_matches_rows():
    n, h = 300, 12
    t0 = pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC")
    t1 = t0 + pd.Timedelta(minutes=5 * h)
    a = list(purged_cv.PurgedKFold(4, t1=t1, t0=t0, embargo=h).split(np.zeros((n, 1))))
    b = list(purged_cv.PurgedKFold(4, t1=np.arange(n) + h, embargo=h).split(np.zeros((n, 1))))
    assert all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
    assert purged_cv.label_span_rows(t0, t1) == h


def test_cpcv_splits_and_paths():
    pytest.importorskip("skfolio")
    cv = purged_cv.cpcv(600, 6, 2, purge_rows=10, embargo_rows=10)
    assert cv.n_splits == math.comb(6, 2) == 15 and cv.n_test_paths == 5
    for train, tests in cv.split(np.zeros((600, 1))):
        for te in tests:
            assert not np.any((train >= te[0] - 10) & (train <= te[-1] + 20))


def test_leakage_demo_domain_check_1_15():
    res = purged_cv.main(["--demo"])
    sh, pu = res["scores"]["shuffled_kfold"]["mean"], res["scores"]["purged_embargoed_kfold"]["mean"]
    print(f"random walk, 20-bar labels: shuffled K-fold {sh:.3f}, purged + embargoed {pu:.3f}")
    assert sh > 0.6 and abs(pu - 0.5) < 0.02
    assert round(sh, 3) == 0.666 and round(pu, 3) == 0.498


# ----------------------------------------------------------------------------- regressions
def test_a_configuration_that_never_traded_counts_as_sharpe_zero(tmp_path, capsys):
    rng = np.random.default_rng(1)
    M = rng.normal(0, 0.01, (1000, 20))
    M[:, 3] += 0.002
    M[:, 0] = 0.0  # never traded: 0/0 Sharpe was NaN, np.argmax picked it as the in-sample best
    got = pbo.pbo(M, 16)
    assert got["pbo"] == 0.0 and np.isfinite(got["logits"]).all()
    assert pbo._sharpe(np.array([5.0]), np.zeros((1, 2)), np.zeros((1, 2))).tolist() == [[0.0, 0.0]]
    f = tmp_path / "dead.csv"
    pd.DataFrame(M).add_prefix("c").to_csv(f, index=False)
    res = dsr.main(["--input", str(f), "--interval", "1d"])  # KMeans raised on NaN correlations
    capsys.readouterr()
    assert res["best_trial"] == "c3" and 0 < res["dsr"] < 1 and any("never moved" in w for w in res["warnings"])
    assert dsr.from_trials(M)["sr_var"] == pytest.approx(np.var(np.r_[0.0, M[:, 1:].mean(0) / M[:, 1:].std(0, ddof=1)], ddof=1))


def test_bad_inputs_fail_with_a_message(tmp_path):
    for argv, msg in ((["--sr", "0.1", "--sr-units", "period", "--n-obs", "1", "--n-trials", "10"], "n-obs"),
                      (["--sr", "0.1", "--sr-units", "period", "--n-obs", "100", "--n-trials", "10",
                        "--sr-var", "0.5", "--var-units", "annual"], "periods-per-year"),
                      (["--sr", "2", "--sr-units", "annual", "--interval", "1D", "--n-obs", "100",
                        "--n-trials", "10"], "interval")):
        with pytest.raises(SystemExit, match=msg):
            dsr.main(argv)
    rng = np.random.default_rng(0)
    f = tmp_path / "trials.csv"
    pd.DataFrame(rng.normal(0, 0.01, (200, 4))).add_prefix("c").to_csv(f, index=False)
    with pytest.raises(SystemExit, match="even"):
        pbo.main(["--input", str(f), "--blocks", "15"])
    short = tmp_path / "short.csv"
    pd.DataFrame(rng.normal(0, 0.01, (20, 4))).add_prefix("c").to_csv(short, index=False)
    with pytest.raises(SystemExit, match="fewer blocks"):  # was a ValueError traceback
        pbo.main(["--input", str(short), "--blocks", "16"])
    s = tmp_path / "samples.csv"
    df = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=300, freq="h", tz="UTC"),
                       "f1": rng.normal(size=300), "y": rng.integers(0, 2, 300)})
    df.to_csv(s, index=False)
    for argv in (["--features", "f1,f2", "--horizon", "5"], ["--features", "f1", "--label", "lab", "--horizon", "5"],
                 ["--features", "f1", "--t1-col", "end"]):
        with pytest.raises(SystemExit, match="no column"):
            purged_cv.main(["--input", str(s)] + argv)
    df["end"] = df["time"] + pd.Timedelta("5h")
    df.loc[295:, "end"] = pd.NaT  # the last labels are not known yet
    df.to_csv(s, index=False)
    with pytest.raises(SystemExit, match="label end unknown"):
        purged_cv.main(["--input", str(s), "--features", "f1", "--t1-col", "end"])
    with pytest.raises(ValueError, match="NaN/NaT"):  # NaT compares False: it would never be purged
        purged_cv.PurgedKFold(5, t1=df["end"], t0=df["time"])
    df["end"] = df["end"].fillna(df["time"].iloc[-1])
    df.drop(columns="time").to_csv(s, index=False)
    with pytest.raises(SystemExit, match="label start"):
        purged_cv.main(["--input", str(s), "--features", "f1", "--t1-col", "end", "--splits-only"])


# ----------------------------------------------------------------------------- regressions (round 2)
def test_a_saved_index_or_a_level_is_not_a_trial(tmp_path, capsys):
    """pandas writes its row index into a CSV by default. pbo.py and dsr.py took 'Unnamed: 0' as a
    trial: it has the best Sharpe in every split, so pure noise gave PBO 0.000 and DSR 1.0000."""
    df = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (1000, 30))).add_prefix("c")
    f = tmp_path / "with_index.csv"
    df.to_csv(f)
    p = pbo.main(["--input", str(f)])
    d = dsr.main(["--input", str(f), "--interval", "1d", "--no-effective-n"])
    capsys.readouterr()
    with_index = np.c_[np.arange(1000.0), df.to_numpy()]  # what the scripts used to read
    t = dsr.from_trials(with_index)
    was = (pbo.pbo(with_index, 16)["pbo"], dsr.evaluate(t["sr"], t["T"], t["n_trials"], t["sr_var"], t["skew"], t["kurt"])["dsr"])
    print(f"30 noise trials saved with their index: PBO {p['pbo']:.3f}, DSR {d['dsr']:.4f}; "
          f"with the index read as a trial, PBO {was[0]:.3f}, DSR {was[1]:.4f}")
    assert f"{was[0]:.3f}" == "0.000" and f"{was[1]:.4f}" == "1.0000" and t["best_column"] == 0
    assert p["n_configs"] == 30 and p["pbo"] > 0.3
    assert d["best_trial"].startswith("c") and not d["passes_95"] and any("row index" in w for w in d["warnings"])
    epoch = df.assign(ts=1_700_000_000 + 86400 * np.arange(1000))
    for name, bad in (("equity", (1 + df).cumprod()), ("epoch", epoch), ("rownumber", df.assign(i=np.arange(1000)))):
        g = tmp_path / f"{name}.csv"
        bad.to_csv(g, index=False)
        for main, extra in ((pbo.main, []), (dsr.main, ["--no-effective-n"])):
            with pytest.raises(SystemExit, match="not per-period returns"):
                main(["--input", str(g)] + extra)


def test_effective_n_on_many_trials_reduces_the_distances_first():
    rng = np.random.default_rng(0)
    F = rng.normal(0, 0.01, (1095, 5))
    M = np.repeat(F, 80, axis=1) + rng.normal(0, 0.004, (1095, 400))  # 400 trials, 5 families
    e = dsr.effective_trials(M)
    assert e["effective_n"] == 5 and "principal components" in e["method"]


def test_dsr_reads_weekly_bars_as_52_a_year_on_either_calendar(tmp_path, capsys):
    df = pd.DataFrame(np.random.default_rng(0).normal(0, 0.02, (300, 10))).add_prefix("c")
    df.insert(0, "time", pd.date_range("2020-01-03", periods=300, freq="W-FRI", tz="UTC"))
    f = tmp_path / "weekly.csv"
    df.to_csv(f, index=False)
    got = [dsr.main(["--input", str(f), "--calendar", c, "--no-effective-n"])["periods_per_year"] for c in ("24/7", "equity")]
    capsys.readouterr()
    assert got == [52, 52]  # were 52.14 and 36 (252 / 7)


def test_label_ends_as_epoch_numbers_or_as_a_series_of_times(tmp_path, capsys):
    n, h = 300, 5
    t = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"time": t, "f1": rng.normal(size=n), "y": rng.integers(0, 2, n)})
    df["end_s"] = ((t + pd.Timedelta(hours=h) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).astype("int64")
    f = tmp_path / "samples.csv"
    df.to_csv(f, index=False)
    epoch = purged_cv.main(["--input", str(f), "--t1-col", "end_s", "--splits-only"])
    rows = purged_cv.main(["--input", str(f), "--horizon", str(h), "--splits-only"])
    capsys.readouterr()
    assert epoch["splits"] == rows["splits"]  # epoch seconds were read as row numbers: nothing left to train on
    assert min(len(s["train"]) for s in epoch["splits"]) > 200
    end = pd.Series(t + pd.Timedelta(hours=h), index=t)  # Lopez de Prado's convention: indexed by label start
    a = list(purged_cv.PurgedKFold(5, t1=end, embargo=h).split())
    b = list(purged_cv.PurgedKFold(5, t1=np.arange(n) + h, embargo=h).split())
    assert all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
    with pytest.raises(ValueError, match="t0"):  # was a numpy UFuncTypeError
        purged_cv.PurgedKFold(5, t1=end.to_numpy(), embargo=h)
