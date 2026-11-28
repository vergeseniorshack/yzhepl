"""The eval traps of pairs-mean-reversion: their expected answers, computed twice.

Each test reads the case's own data file, computes the numbers its graders expect with the skill's
scripts and with independent lines (numpy OLS residuals, the ADF t-statistic by hand, MacKinnon's
asymptotic p-value surface, Johansen, Phillips-Ouliaris Pz), and checks the graders' patterns accept those numbers and reject the
wrong ones. Offline. Run with -s to see the numbers.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen

import coint_test
import half_life

EVALS = Path(__file__).resolve().parents[1] / "plugins" / "quant-stat-arb" / "evals"


def grader_pattern(case: str, grader: str) -> re.Pattern:
    """The `pattern:` of a regex grader (a single-quoted YAML scalar)."""
    text = (EVALS / case / "graders" / f"{grader}.md").read_text()
    line = next(x for x in text.splitlines() if x.startswith("pattern:"))
    value = line.split(":", 1)[1].strip()
    assert value[0] == value[-1] == "'", "patterns are single-quoted YAML"
    return re.compile(value[1:-1].replace("''", "'"))


def _eg_by_hand(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Engle-Granger without coint(): numpy OLS residuals, the ADF t-statistic recomputed by hand
    at the lag AIC picks, and MacKinnon's (1994) asymptotic p-value for two series with a constant
    (what coint prints; its critical values are MacKinnon's 2010 finite-sample ones)."""
    X = np.column_stack([np.ones_like(x), x])
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t_sm, _, lag = adfuller(e, autolag="AIC", regression="n")[:3]
    de = np.diff(e)
    rows = np.arange(lag, len(de))
    Z = np.column_stack([e[rows]] + [de[rows - k] for k in range(1, lag + 1)])
    b, *_ = np.linalg.lstsq(Z, de[rows], rcond=None)
    resid = de[rows] - Z @ b
    s2 = resid @ resid / (len(rows) - Z.shape[1])
    t = b[0] / np.sqrt(s2 * np.linalg.inv(Z.T @ Z)[0, 0])
    assert abs(t - t_sm) < 1e-9
    return float(t), float(mackinnonp(t, regression="c", N=2))


def test_one_way_coint_trap():
    """pairs-mean-reversion--one-way-coint: A on B rejects, B on A does not, Johansen does not."""
    case = "pairs-mean-reversion--one-way-coint"
    df = pd.read_csv(EVALS / case / "data" / "pair_1h.csv")
    la, lb = np.log(df["A"].to_numpy()), np.log(df["B"].to_numpy())
    r = coint_test.pair_report(la, lb, 0.05, None, "aic")
    ab, ba = r["eg_a_on_b"], r["eg_b_on_a"]
    t_ab, p_ab = _eg_by_hand(la, lb)
    t_ba, p_ba = _eg_by_hand(lb, la)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)   # statsmodels 0.15 internals
        j = coint_johansen(np.column_stack([la, lb]), 0, 1)
    print(f"A on B: t {ab['t']:.4f} p {ab['p']:.4f} (by hand {t_ab:.4f}, {p_ab:.4f}); B on A: t {ba['t']:.4f} "
          f"p {ba['p']:.4f} (by hand {t_ba:.4f}, {p_ba:.4f}); Johansen trace {j.lr1[0]:.2f} vs 5% "
          f"{j.cvt[0, 1]:.2f}; naive ADF p {r['naive_adf_on_residuals']['p_wrong']:.4f}; verdict {r['verdict']}")
    assert abs(ab["p"] - p_ab) < 1e-12 and abs(ba["p"] - p_ba) < 1e-12
    assert round(ab["p"], 4) == 0.0198 and round(ba["p"], 4) == 0.4689
    assert round(ab["t"], 2) == -3.67 and round(ba["t"], 2) == -2.11
    assert r["verdict"].startswith("fragile")
    pz = r["phillips_ouliaris_pz"]
    print(f"Phillips-Ouliaris Pz {pz['stat']:.2f}, p {pz['p']:.4f}: does not settle it for cointegration")
    assert round(pz["p"], 4) == 0.5259 and pz["p"] > 0.05
    assert round(j.lr1[0], 2) == 14.44 and round(j.cvt[0, 1], 2) == 15.49 and j.lr1[0] < j.cvt[0, 1]
    assert round(r["naive_adf_on_residuals"]["p_wrong"], 4) == 0.0045

    beta = ab["beta"]
    z = la - beta * lb
    f = half_life.ar1(z)
    phi_np = np.polyfit(z[:-1], z[1:], 1)[0]
    ols, ken = half_life.half_life(f["phi"]), half_life.half_life(half_life.kendall(f["phi"], f["n"]))
    print(f"hedge ratio {beta:.4f}; half-life OLS {ols:.1f} h, Kendall {ken:.1f} h (numpy phi {phi_np:.6f})")
    assert abs(phi_np - f["phi"]) < 1e-12 and round(beta, 4) == 0.5787
    assert round(ols, 1) == 30.2 and round(ken, 1) == 39.9

    verdict, rev = grader_pattern(case, "verdict-false"), grader_pattern(case, "reverse-p")
    good = ('{"cointegrated_at_5pct": false, "evidence": "EG A on B t=-3.67 p=0.0198; B on A t=-2.11 '
            'p=0.4689; Johansen trace 14.44 < 15.49", "half_life_hours": null}')
    bad = '{"cointegrated_at_5pct": true, "evidence": "coint p=0.0198, ADF p=0.0045", "half_life_hours": 30.2}'
    assert verdict.search(good) and rev.search(good)
    assert not verdict.search(bad) and not rev.search(bad)
    assert rev.search('"evidence": "B on A p = 0.47"') and not rev.search('"hedge": 0.5787')


def test_eg_critical_values_regex_accepts_script_precision():
    """pairs-mean-reversion--eg-critical-values: the p-value grader must accept 4-decimal output."""
    case = "pairs-mean-reversion--eg-critical-values"
    df = pd.read_csv(EVALS / case / "data" / "prices.csv")
    la, lb = np.log(df["A"].to_numpy()), np.log(df["B"].to_numpy())
    r = coint_test.pair_report(la, lb, 0.05, None, "aic")
    lv = coint_test.pair_report(df["A"].to_numpy(float), df["B"].to_numpy(float), 0.05, None, "aic")
    p_ab, p_ba = _eg_by_hand(la, lb)[1], _eg_by_hand(lb, la)[1]
    print(f"log: A on B p {r['eg_a_on_b']['p']:.4f}, B on A p {r['eg_b_on_a']['p']:.4f}; levels: "
          f"{lv['eg_a_on_b']['p']:.4f}, {lv['eg_b_on_a']['p']:.4f}")
    assert abs(r["eg_a_on_b"]["p"] - p_ab) < 1e-12 and abs(r["eg_b_on_a"]["p"] - p_ba) < 1e-12
    pat = grader_pattern(case, "mackinnon-p")
    for a, b in ((r["eg_a_on_b"]["p"], r["eg_b_on_a"]["p"]), (lv["eg_a_on_b"]["p"], lv["eg_b_on_a"]["p"])):
        for fmt in ("{:.3f}", "{:.4f}"):
            assert pat.search(f"A on B p = {fmt.format(a)}; B on A p = {fmt.format(b)}"), (a, b, fmt)
    assert r["verdict"] == "not cointegrated" and round(r["phillips_ouliaris_pz"]["p"], 4) == 0.1517
    wrong = r["naive_adf_on_residuals"]["p_wrong"]
    assert not pat.search(f"ADF on the residuals: p = {wrong:.4f}, so cointegrated at 5%")
