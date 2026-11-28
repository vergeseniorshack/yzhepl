#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Cointegration tests that use the right critical values: Engle-Granger in both directions
(statsmodels `coint`; the decision uses MacKinnon's (2010) finite-sample critical value, and the
p-value it prints is MacKinnon's (1994) asymptotic one), the Phillips-Ouliaris Pz test (arch), whose
answer does not depend on which series comes first, Johansen for baskets, and a screen over many
pairs with the number tested and a Benjamini-Hochberg adjustment.

    python3 coint_test.py --input prices.parquet --a ETH --b BTC
    python3 coint_test.py --input prices.parquet --cols ETH BTC SOL          # basket: Johansen + Pz
    python3 coint_test.py --input prices.parquet --screen                    # every pair of columns
    python3 coint_test.py --source aperiodic --sample btc-5m --dataset derivative_price \
        --a last_price --b index_price                                       # positive control

A pair is cointegrated when both Engle-Granger directions reject, or when one does and Pz rejects
too; one direction alone is "fragile". --n-tested N applies Bonferroni to that decision.

Input: a time column (`time`, or --time-col) and one price column per instrument, aligned on the
same bars. Log prices are used unless --no-log. Pass --formation-end to estimate on the formation
window only. The naive ADF-on-residuals p-value is printed for contrast only: its critical values
are wrong for estimated residuals. Offline except --source aperiodic; never places orders.
"""
from __future__ import annotations

import argparse
import inspect
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch.unitroot.cointegration import phillips_ouliaris
from arch.utility.exceptions import InfeasibleTestException
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qsio  # noqa: E402

# statsmodels 0.15 announces that adfuller will return a result object; ask for today's tuple
# explicitly where the keyword exists (older statsmodels has no such keyword and returns a tuple).
ADF_KW = {"result_object": False} if "result_object" in inspect.signature(adfuller).parameters else {}
MIN_BARS = 20
SHORT_BARS = 100                  # below this, say that Engle-Granger over-rejects (see SKILL.md)
ALPHAS = (0.01, 0.05, 0.10)       # the levels MacKinnon (2010) tabulates


SQRTEPS = np.sqrt(np.finfo(np.double).eps)
FAST = True     # tests set False to compare against statsmodels' own coint


def _adf_no_trend(x: np.ndarray, maxlag: int | None, autolag: str | None) -> float | None:
    """statsmodels' adfuller(x, maxlag, autolag, regression="n") statistic, computed from one QR.

    adfuller fits one OLS (an SVD each) per candidate lag, about 37 at a year of hourly bars: 0.8 s
    per call and 10 minutes for a 30-asset screen. The candidates are nested prefixes of the same
    columns, so one QR of [X | y] gives every residual sum of squares. The lag rule (smallest AIC
    or BIC, ties to the shorter lag), the sample and the refit are statsmodels' own. Returns None
    when statsmodels must decide: an AIC near-tie, a rank-deficient design, or input it rejects."""
    x = np.asarray(x, float)
    if not np.isfinite(x).all() or x.max() == x.min():
        return None
    nobs0 = len(x)
    if maxlag is None:
        maxlag = min(nobs0 // 2 - 1, int(np.ceil(12.0 * np.power(nobs0 / 100.0, 1 / 4.0))))
        if maxlag < 0:
            return None
    elif maxlag > nobs0 // 2 - 1:
        return None
    xdiff = np.diff(x)

    def design(lags: int):
        n = len(xdiff) - lags
        X = np.empty((n, lags + 1))
        X[:, 0] = x[-n - 1:-1]                      # the lagged level
        for j in range(1, lags + 1):
            X[:, j] = xdiff[lags - j:lags - j + n]  # lagged differences, as lagmat(trim="both")
        return X, xdiff[-n:]

    used = maxlag
    if autolag:
        X, y = design(maxlag)
        n, K = X.shape
        R = np.linalg.qr(np.column_stack([X, y]), mode="r")
        d = np.abs(np.diag(R[:K, :K]))
        if d.min() <= 1e-10 * d.max():
            return None
        z2 = R[:K, K] ** 2
        tail = np.append(np.cumsum(z2[::-1])[::-1], 0.0)  # tail[j] = sum of z2[j:]
        ssr = tail[1:] + R[K, K] ** 2                     # ssr[k-1]: the first k columns
        if not (ssr > 0).all():
            return None
        k = np.arange(1, K + 1)
        llf = -n / 2 * np.log(2 * np.pi) - n / 2 * np.log(ssr / n) - n / 2
        pen = {"aic": 2.0 * k, "bic": np.log(n) * k}.get(autolag.lower())
        if pen is None:                              # t-stat lag rule: statsmodels
            return None
        ic = -2 * llf + pen
        best = int(np.argmin(ic))
        if K > 1 and np.sort(ic)[1] - ic[best] < 1e-8 * max(1.0, abs(ic[best])):
            return None                              # a near-tie: float error could flip it
        used = best
    X, y = design(used)
    n, K = X.shape
    Q, R = np.linalg.qr(X)
    d = np.abs(np.diag(R))
    if d.min() <= 1e-10 * d.max() or n <= K:
        return None
    b = np.linalg.solve(R, Q.T @ y)
    resid = y - X @ b
    s2 = float(resid @ resid) / (n - K)
    rinv0 = np.linalg.solve(R.T, np.eye(K)[:, 0])  # first row of R^-1, as a column
    return float(b[0] / np.sqrt(s2 * float(rinv0 @ rinv0)))


def _coint_fast(y: np.ndarray, x: np.ndarray, trend: str, maxlag, autolag):
    """statsmodels' coint(y, x, trend="c") for one regressor, through _adf_no_trend; None when
    statsmodels must decide (other trends, near-collinear legs, the cases above)."""
    if trend != "c":
        return None
    y, x = np.asarray(y, float), np.asarray(x, float)
    X = np.column_stack([x, np.ones_like(x)])         # add_trend(prepend=False): [x, const]
    params, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ params
    tss = float(((y - y.mean()) ** 2).sum())
    if tss == 0 or not 1 - float(resid @ resid) / tss < 1 - 100 * SQRTEPS - 1e-12:
        return None
    t = _adf_no_trend(resid, maxlag, autolag)
    if t is None:
        return None
    crit = mackinnoncrit(N=2, regression=trend, nobs=len(y) - 1)
    return t, float(mackinnonp(t, regression=trend, N=2)), crit, float(params[1]), float(params[0])


def engle_granger(y: np.ndarray, x: np.ndarray, maxlag: int | None = None,
                  autolag: str | None = "aic", trend: str = "c") -> dict:
    """EG test of y on x (statsmodels coint): the residual ADF statistic, MacKinnon's (1994)
    asymptotic p-value and MacKinnon's (2010) finite-sample critical values at 1, 5 and 10%.
    The same numbers as coint, about 50x faster (_coint_fast); statsmodels decides the edge cases."""
    fast = _coint_fast(y, x, trend, maxlag, autolag) if FAST else None
    if fast is not None:
        t, p, cv, a, b = fast
        return {"t": float(t), "p": p, "crit_1_5_10": [float(c) for c in cv], "alpha": a, "beta": b}
    t, p, cv = coint(y, x, trend=trend, maxlag=maxlag, autolag=autolag)
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    return {"t": float(t), "p": float(p), "crit_1_5_10": [float(c) for c in cv],
            "alpha": float(fit.params[0]), "beta": float(fit.params[1])}


def eg_rejects(eg: dict, alpha: float) -> bool:
    """Reject at MacKinnon's (2010) finite-sample critical value when alpha is 1, 5 or 10%. The
    asymptotic p-value rejects more often in short samples (see SHORT_BARS)."""
    for k, a in enumerate(ALPHAS):
        if abs(alpha - a) < 1e-12:
            return eg["t"] < eg["crit_1_5_10"][k]
    return eg["p"] < alpha


def phillips_ouliaris_pz(Y: np.ndarray, trend: str = "c") -> dict:
    """Phillips and Ouliaris (1990) Pz test (arch): H0 no cointegration among the columns of Y.
    It is the same whichever column is first, so it settles a pair whose Engle-Granger result
    depends on the direction. An exact linear relation is cointegrated (p = 0), as in coint."""
    try:
        r = phillips_ouliaris(Y[:, 0], Y[:, 1:], trend=trend, test_type="Pz")
    except InfeasibleTestException:
        return {"stat": float("inf"), "p": 0.0}
    return {"stat": float(r.stat), "p": float(r.pvalue)}


def naive_adf_on_residuals(y: np.ndarray, x: np.ndarray, maxlag: int | None = None,
                           autolag: str | None = "AIC") -> dict:
    """The common mistake: OLS residuals into adfuller, read against ADF critical values
    (-2.87 at 5%). Returned only to show how far it is from the EG answer."""
    resid = sm.OLS(y, sm.add_constant(x)).fit().resid
    st, p = adfuller(resid, maxlag=maxlag, autolag=autolag, **ADF_KW)[:2]
    return {"t": float(st), "p_wrong": float(p)}


def johansen(Y: np.ndarray, det_order: int = 0, k_ar_diff: int = 1, alpha: float = 0.05) -> dict:
    """Johansen trace test (statsmodels); rank = number of hypotheses r <= k rejected in sequence.
    det_order 0 is an unrestricted constant, whose critical values assume prices that drift: on
    driftless prices it over-rejects at any sample size (see SKILL.md), so check with Pz."""
    col = {0.10: 0, 0.05: 1, 0.01: 2}[min(ALPHAS, key=lambda a: abs(a - alpha))]
    with warnings.catch_warnings():   # statsmodels casts eigenvalues with ~0 imaginary parts
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        r = coint_johansen(Y, det_order, k_ar_diff)
    trace, cv = r.lr1, r.cvt[:, col]
    rank = 0
    while rank < len(trace) and trace[rank] > cv[rank]:
        rank += 1
    v0 = r.evec[:, 0]
    denom = v0[0] if abs(v0[0]) > 1e-12 else v0[int(np.argmax(np.abs(v0)))]
    vec = v0 / denom if abs(denom) > 1e-12 else v0
    return {"trace": trace.tolist(), "crit": cv.tolist(), "rank": int(rank),
            "first_vector_normalised": vec.tolist()}


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    adj[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(adj, 1.0)


def pair_report(a: np.ndarray, b: np.ndarray, alpha: float, maxlag, autolag, n_tested: int = 1) -> dict:
    """Both EG directions, Pz, the naive ADF and the verdict. Cointegrated: both directions
    reject, or one does and Pz rejects too. With n_tested > 1 the decision is Bonferroni on
    p_rule = max(smaller EG p, min(larger EG p, Pz p)), the p-value of that rule."""
    ab = engle_granger(a, b, maxlag, autolag)
    ba = engle_granger(b, a, maxlag, autolag)
    pz = phillips_ouliaris_pz(np.column_stack([a, b]))
    naive = naive_adf_on_residuals(a, b, maxlag, "AIC" if autolag else None)
    lo, hi = sorted((ab["p"], ba["p"]))
    p_rule = max(lo, min(hi, pz["p"]))
    out = {"eg_a_on_b": ab, "eg_b_on_a": ba, "phillips_ouliaris_pz": pz, "naive_adf_on_residuals": naive,
           "p_rule": p_rule, "corr_of_levels": float(np.corrcoef(a, b)[0, 1])}
    if n_tested > 1:
        pb = min(1.0, p_rule * n_tested)
        out["p_bonferroni"] = pb
        out["verdict"] = (f"cointegrated after Bonferroni over {n_tested} pairs (p = {pb:.4f})" if pb < alpha
                          else f"not cointegrated after Bonferroni over {n_tested} pairs (p = {pb:.4f})")
        return out
    rej = (eg_rejects(ab, alpha), eg_rejects(ba, alpha))
    if all(rej):
        verdict = "cointegrated (both directions reject)"
    elif any(rej) and pz["p"] < alpha:
        verdict = ("cointegrated (one direction rejects, and Phillips-Ouliaris Pz, which does not "
                   "depend on the direction, rejects too)")
    elif any(rej):
        verdict = ("fragile (only one direction rejects and Phillips-Ouliaris Pz does not: not shown "
                   "to be cointegrated)")
    else:
        verdict = "not cointegrated"
    out["verdict"] = verdict
    return out


def screen(df: pd.DataFrame, cols: list[str], alpha: float, maxlag, autolag) -> pd.DataFrame:
    """Every pair, on the rule pair_report decides by: p_pair = max(smaller EG p, min(larger EG p,
    Pz p)), so a pair the screen keeps is one the pair test would call cointegrated."""
    rows = []
    for a, b in itertools.combinations(cols, 2):
        x, y = df[a].values, df[b].values
        pa = engle_granger(x, y, maxlag, autolag)["p"]
        pb = engle_granger(y, x, maxlag, autolag)["p"]
        pz = phillips_ouliaris_pz(np.column_stack([x, y]))["p"]
        lo, hi = sorted((pa, pb))
        rows.append({"a": a, "b": b, "p_a_on_b": pa, "p_b_on_a": pb, "p_pz": pz,
                     "p_pair": max(lo, min(hi, pz))})
    out = pd.DataFrame(rows)
    out["p_bh"] = bh_adjust(out["p_pair"].values)
    return out.sort_values("p_pair").reset_index(drop=True)


def utc_time(text: str, flag: str) -> pd.Timestamp:
    try:
        t = pd.Timestamp(text)
    except ValueError:
        raise SystemExit(f"{flag} {text!r} is not a time; use e.g. 2026-09-01 or 2026-09-01T12:00Z") from None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(ap)
    ap.add_argument("--a", help="first price column (the dependent leg in the first EG direction)")
    ap.add_argument("--b", help="second price column")
    ap.add_argument("--cols", nargs="+", help="three or more columns: Johansen basket test")
    ap.add_argument("--screen", action="store_true",
                    help="test every pair of --cols (or of all numeric columns) with BH adjustment")
    ap.add_argument("--no-log", action="store_true", help="test price levels instead of log prices")
    ap.add_argument("--formation-end", default=None, help="use only bars before this time (UTC)")
    ap.add_argument("--alpha", type=float, default=0.05, choices=ALPHAS,
                    help="test level: 0.01, 0.05 (default) or 0.10, the levels with finite-sample "
                         "critical values")
    ap.add_argument("--n-tested", type=int, default=1,
                    help="pairs screened to find this one (also those tried elsewhere): Bonferroni")
    ap.add_argument("--maxlag", type=int, default=None, help="ADF lags in the EG test (default: AIC)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    df, prov = qsio.load_from_args(args)
    tc = args.time_col
    if args.formation_end:
        if tc not in df.columns:
            raise SystemExit(f"--formation-end needs the time column '{tc}'")
        df = df[df[tc] < utc_time(args.formation_end, "--formation-end")]
    if bool(args.a) != bool(args.b):
        raise SystemExit("pass both --a and --b (a pair), --cols A B C (a basket), or --screen")
    cols = args.cols or ([args.a, args.b] if args.a and args.b else
                         [c for c in df.columns if c != tc and pd.api.types.is_numeric_dtype(df[c])])
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"columns {missing} not found; columns are {list(df.columns)}")
    if len(cols) < 2:
        raise SystemExit(f"need at least two price columns, got {cols}: pass --a and --b, or --cols")
    if args.n_tested < 1:
        raise SystemExit("--n-tested counts the pairs tried, including this one: at least 1")
    if len(cols) > 12 and not args.screen:
        raise SystemExit(f"{len(cols)} columns: Johansen critical values exist for up to 12 series; "
                         "pass --cols with fewer, or --screen to test every pair")
    px = df[cols].astype(float)
    if len(px) < MIN_BARS:
        raise SystemExit(f"{len(px)} bars (after --formation-end): a cointegration test needs at least "
                         f"{MIN_BARS}, and hundreds to have any power; add history")
    flat = [c for c in cols if px[c].nunique() < 2]
    if flat:
        raise SystemExit(f"constant price column(s) {flat}: nothing to test; check the data")
    if px.isna().any().any():
        raise SystemExit(f"{int(px.isna().any(axis=1).sum())} rows have a missing price: align the "
                         "series on common bars first (inner join on time), do not forward-fill gaps")
    if not args.no_log:
        if (px <= 0).any().any():
            raise SystemExit("non-positive prices: cannot take logs (use --no-log for spreads/rates)")
        px = np.log(px)
    autolag = None if args.maxlag is not None else "aic"
    lvl = "levels" if args.no_log else "log prices"
    print(f"## Cointegration ({lvl}, {len(px)} bars)\n\n- Data: {prov}.")
    out: dict = {"provenance": prov, "n": int(len(px)), "log": not args.no_log}

    lv = f"{args.alpha:.0%}"
    short = len(px) < SHORT_BARS
    if args.screen:
        tab = screen(px, cols, args.alpha, args.maxlag, autolag)
        n = len(tab)
        raw = int((tab["p_pair"] < args.alpha).sum())
        bh = int((tab["p_bh"] < args.alpha).sum())
        print(f"- Pairs tested: {n}. p_pair = the larger Engle-Granger p-value of the two directions, "
              "or Phillips-Ouliaris Pz's when that is smaller and one direction already rejects: "
              "the rule the single-pair verdict uses (MacKinnon's asymptotic p-values).")
        print(f"- Raw p_pair < {args.alpha}: {raw} of {n} pairs. After Benjamini-Hochberg: {bh}. "
              "A raw hit among this many tests is not evidence on its own.\n")
        print("| a | b | p a~b | p b~a | p Pz | p_pair | p_BH |\n|---|---|---|---|---|---|---|")
        for r in tab.head(10).itertuples():
            print(f"| {r.a} | {r.b} | {r.p_a_on_b:.4f} | {r.p_b_on_a:.4f} | {r.p_pz:.4f} | "
                  f"{r.p_pair:.4f} | {r.p_bh:.4f} |")
        if short:
            print(f"\nUnder {SHORT_BARS} bars these asymptotic p-values are too small: at 50 bars 9.7% of "
                  "pairs of independent random walks have p < 0.05.")
        print("\nReport N with any pair you keep, and hand the selection to overfitting-control.")
        out["screen"] = tab.to_dict("records")
        out.update(pairs_tested=n, raw_rejections=raw, bh_rejections=bh)
    elif len(cols) == 2:
        r = pair_report(px[cols[0]].values, px[cols[1]].values, args.alpha, args.maxlag, autolag,
                        args.n_tested)
        a, b = cols
        ab, ba, pz, nv = r["eg_a_on_b"], r["eg_b_on_a"], r["phillips_ouliaris_pz"], r["naive_adf_on_residuals"]
        k = ALPHAS.index(args.alpha)
        for name, e in ((f"{a} on {b}", ab), (f"{b} on {a}", ba)):
            print(f"- Engle-Granger {name}: t = {e['t']:.2f} against a {lv} critical value of "
                  f"{e['crit_1_5_10'][k]:.2f} (MacKinnon 2010, {len(px)} bars); asymptotic MacKinnon "
                  f"p = {e['p']:.4f}" + (f"; hedge ratio {e['beta']:.4f}." if e is ab else "."))
            if (e["t"] < e["crit_1_5_10"][k]) != (e["p"] < args.alpha):
                print(f"  The critical value and the asymptotic p-value disagree at {lv}; the critical "
                      "value decides (the p-value is liberal in short samples).")
        print(f"- Phillips-Ouliaris Pz (the same in either direction): Pz = {pz['stat']:.2f}, "
              f"p = {pz['p']:.4f}.")
        print(f"- **Verdict at {lv}: {r['verdict']}.**")
        if short:
            print(f"- Under {SHORT_BARS} bars Engle-Granger rejects too often: at 50 bars, with AIC "
                  "choosing the lags, 7.8% of pairs of independent random walks reject at the 5% "
                  "critical value (9.7% on the asymptotic p-value). Add history before trusting a "
                  "rejection.")
        print(f"- Do not use: ADF on the OLS residuals reads p = {nv['p_wrong']:.4f} (t = {nv['t']:.2f}) "
              "against ADF critical values (-2.87 at 5%), which ignore that the hedge ratio was "
              "estimated.")
        print(f"- Correlation of the {lvl}: {r['corr_of_levels']:.3f} (not evidence of cointegration).")
        print("- Hedge ratio above is full-sample: descriptive only. Trade with a trailing estimate "
              "(spread_backtest.py).")
        out.update(r)
    else:
        j = johansen(px.values, alpha=args.alpha)
        pz = phillips_ouliaris_pz(px.values)
        print(f"- Johansen trace test, {len(cols)} series (statsmodels, unrestricted constant, 1 lagged "
              "difference):")
        print(f"\n| H0 | trace | {lv} critical |\n|---|---|---|")
        for k, (t, c) in enumerate(zip(j["trace"], j["crit"])):
            print(f"| rank <= {k} | {t:.2f} | {c:.2f} |")
        print(f"\n- Johansen rank at {lv}: {j['rank']}. First vector (normalised on {cols[0]}): "
              + ", ".join(f"{c} {v:.4f}" for c, v in zip(cols, j["first_vector_normalised"])) + ".")
        print(f"- Phillips-Ouliaris Pz, no cointegration against some: Pz = {pz['stat']:.2f}, p = {pz['p']:.4f}.")
        verdict = ("cointegrated (Johansen and Pz both reject)" if j["rank"] > 0 and pz["p"] < args.alpha
                   else "not cointegrated" if j["rank"] == 0 and pz["p"] >= args.alpha
                   else "fragile (Johansen and Pz disagree: not shown to be cointegrated)")
        print(f"- **Verdict at {lv}: {verdict}.**")
        print("- statsmodels' constant assumes prices that drift; on driftless prices its trace test "
              "calls about 11% of unrelated pairs cointegrated at 5%, at 500 bars and at 5,000. Pz "
              "keeps its size either way. Confirm a basket out of sample.")
        out["johansen"] = j
        out["phillips_ouliaris_pz"] = pz
        out["verdict"] = verdict
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
