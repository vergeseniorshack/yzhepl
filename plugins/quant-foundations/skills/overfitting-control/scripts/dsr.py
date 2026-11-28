#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Is the best of N backtests real? Deflated Sharpe Ratio, with the number of trials stated.

    # every configuration you tried, as a T x N matrix of per-period returns (best: this)
    python dsr.py --input trials.parquet --interval 1d
    python dsr.py --input trials.parquet --n-trials 340    # 340 were tried; the file keeps 200

    # only the summary is known: say the units of the Sharpe out loud
    python dsr.py --sr 2.1 --sr-units annual --periods-per-year 365 --n-obs 1095 --n-trials 200

    # Bailey and Lopez de Prado (2014), the paper's example: DSR 0.9004
    python dsr.py --sr 2.5 --sr-units annual --periods-per-year 250 --n-obs 1250 --n-trials 100 \\
        --sr-var 0.5 --skew -3 --kurt 10

Every formula runs on the PER-PERIOD Sharpe (daily Sharpe for daily returns) and RAW kurtosis
(normal = 3). The script converts annual inputs itself: plugging an annualised Sharpe into the
per-period formula turns the paper's 0.9004 into 0.99999994.

Without the trial matrix, the variance of the trials' Sharpe ratios is unknown. The default then
assumes the trials were independent and had no skill, so their Sharpe estimates vary only by
sampling error: V = 1 / (T - 1) per period. Pass --sr-var if you know it.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd

import qsio

N01 = NormalDist()
EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------- formulas
def psr(sr: float, T: int, skew: float = 0.0, kurt: float = 3.0, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio, eq. 11 of Bailey and Lopez de Prado (2012). Per-period sr; raw kurt."""
    v = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    return float(N01.cdf((sr - sr_star) * math.sqrt(T - 1) / math.sqrt(v)))


def min_trl(sr: float, skew: float = 0.0, kurt: float = 3.0, sr_star: float = 0.0,
            alpha: float = 0.05) -> float:
    """Minimum track record length (observations) for PSR(sr_star) >= 1 - alpha, eq. 13 (2012)."""
    if sr <= sr_star:
        return float("inf")
    return 1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) * (N01.inv_cdf(1 - alpha) / (sr - sr_star)) ** 2


def expected_max_sr(n_trials: int, sr_var: float) -> float:
    """SR_0: expected maximum Sharpe of n_trials skill-less trials, eq. 2 of the 2014 DSR paper."""
    if n_trials < 2:
        return 0.0
    return math.sqrt(sr_var) * ((1 - EULER_GAMMA) * N01.inv_cdf(1 - 1 / n_trials)
                                + EULER_GAMMA * N01.inv_cdf(1 - 1 / (n_trials * math.e)))


def dsr(sr: float, T: int, skew: float, kurt: float, n_trials: int, sr_var: float) -> float:
    """Deflated Sharpe Ratio = PSR against SR_0 (Bailey and Lopez de Prado 2014)."""
    return psr(sr, T, skew, kurt, expected_max_sr(n_trials, sr_var))


def check_kurtosis(skew: float, kurt: float) -> None:
    """Raw kurtosis is at least 1 + skew^2. Anything lower was excess kurtosis (scipy, pandas)."""
    if kurt < 1.0 + skew ** 2:
        raise SystemExit(f"kurtosis {kurt} is impossible as RAW kurtosis with skew {skew} "
                         f"(raw >= 1 + skew^2 = {1 + skew ** 2:.3f}). It looks like EXCESS kurtosis "
                         "(scipy.stats.kurtosis and pandas .kurt() return excess): pass --excess-kurt "
                         "instead, or add 3.")


# --------------------------------------------------------------------------- the trial matrix
def trial_matrix(df: pd.DataFrame, time_col: str = "time") -> tuple[pd.DataFrame, list[str]]:
    """The numeric T x N trial columns of a loaded file, refusing what is not per-period returns.

    A pandas index saved by to_csv ('Unnamed: 0') is dropped with a note. A column whose lag-1
    autocorrelation is above 0.9 is a level (equity, price, cumulative return), a row counter or an
    epoch time, or overlapping multi-period returns: it would be the "best" trial in every split,
    giving PBO 0 and DSR 1 on pure noise, so it is an error."""
    notes = []
    drop = [c for c in df.columns if c == time_col or str(c).startswith("Unnamed: ")]
    if any(c != time_col for c in drop):
        notes.append(f"dropped {[c for c in drop if c != time_col]}: a saved row index, not a trial")
    M = df.drop(columns=drop).select_dtypes("number")
    n0 = len(M)
    M = M.dropna()
    if len(M) < n0:
        notes.append(f"dropped {n0 - len(M)} rows with a missing return in some trial")
    if len(M) > 3:
        X = M.to_numpy(dtype=float)
        a, b = X[1:] - X[1:].mean(0), X[:-1] - X[:-1].mean(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ac1 = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
        bad = [(c, float(v)) for c, v in zip(M.columns, ac1) if v > 0.9]
        if bad:
            names = ", ".join(f"'{c}' ({v:.2f})" for c, v in bad[:5]) + (", ..." if len(bad) > 5 else "")
            raise SystemExit(f"{len(bad)} column(s) are not per-period returns: lag-1 autocorrelation {names}. "
                             "That is a level (equity, price, cumulative return), a row number or epoch time, "
                             "or overlapping multi-period returns. Pass one column of per-period returns per "
                             "trial (df.pct_change() of an equity curve) and drop index columns")
    return M, notes


# --------------------------------------------------------------------------- effective N
def effective_trials(M: np.ndarray, k_max: int = 40, seed: int = 0, min_silhouette: float = 0.25,
                     pca_above: int = 300, pca_dims: int = 100) -> dict:
    """Cluster the trials on correlation distance sqrt((1 - rho) / 2) with k-means and pick k by
    the mean / std of silhouette scores (Lopez de Prado and Lewis 2019, simplified). When the best
    clustering has a mean silhouette under 0.25 (no real structure; Kaufman and Rousseeuw 1990) the
    trials count as independent: effective N = N. Cluster returns are inverse-variance weighted."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_samples
    N = M.shape[1]
    if N < 4:
        return {"effective_n": N, "method": "too few trials to cluster"}
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(M, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)  # a column that never moves correlates with nothing
    np.fill_diagonal(C, 1.0)
    D = np.sqrt(np.clip(0.5 * (1.0 - C), 0.0, None))
    best = (-np.inf, None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reduced = N > pca_above  # k-means on N points in N dimensions: 1,000 trials took over two
        if reduced:              # minutes. The top principal components of the distance rows keep
            from sklearn.decomposition import PCA  # the clusters and take seconds.
            D = PCA(pca_dims, svd_solver="randomized", random_state=seed).fit_transform(D)
        for k in range(2, min(N - 1, k_max) + 1):
            lab = KMeans(k, n_init=3, random_state=seed).fit(D).labels_
            if len(np.unique(lab)) < 2:
                continue
            s = silhouette_samples(D, lab)
            q = s.mean() / s.std() if s.std() > 0 else -np.inf
            if q > best[0]:
                best = (q, lab, float(s.mean()))
    q, lab, mean_sil = best
    if lab is None or mean_sil < min_silhouette:
        return {"effective_n": N, "mean_silhouette": mean_sil,
                "method": "no cluster structure (mean silhouette < 0.25): trials count as independent"}
    srs = []
    for c in np.unique(lab):
        X = M[:, lab == c]
        v = X.var(axis=0, ddof=1)
        if not (v > 0).any():
            srs.append(0.0)
            continue
        w = np.where(v > 0, 1.0 / np.where(v > 0, v, 1.0), 0.0)
        rc = X @ (w / w.sum())
        sd = float(rc.std(ddof=1))
        srs.append(float(rc.mean() / sd) if sd > 0 else 0.0)
    return {"effective_n": int(len(srs)), "mean_silhouette": mean_sil,
            "cluster_sr_var": float(np.var(srs, ddof=1)) if len(srs) > 1 else None,
            "cluster_sizes": [int((lab == c).sum()) for c in np.unique(lab)],
            "method": "k-means on correlation distance, k by silhouette t-stat (ONC, simplified)"
                      + (f"; distances reduced to {pca_dims} principal components" if reduced else "")}


# --------------------------------------------------------------------------- evaluation
def evaluate(sr: float, T: int, n_trials: int, sr_var: float | None, skew: float = 0.0,
             kurt: float = 3.0, ppy: float | None = None, variance_note: str | None = None) -> dict:
    """All inputs per period. Returns the deflation summary."""
    assumed = sr_var is None
    if assumed:
        sr_var = 1.0 / (T - 1)
        variance_note = ("assumed: trials independent and without skill, V[SR] = 1/(T-1) per period; "
                         "pass --sr-var or the trial matrix for the real value")
    sr0 = expected_max_sr(n_trials, sr_var)
    d = dsr(sr, T, skew, kurt, n_trials, sr_var)
    ann = (lambda x: x * math.sqrt(ppy)) if ppy else (lambda x: None)
    mt = min_trl(sr, skew, kurt, sr0)
    out = {"sr_per_period": sr, "sr_annual": ann(sr), "n_obs": T, "n_trials": n_trials,
           "sr_var_per_period": sr_var, "sr_var_annual": sr_var * ppy if ppy else None,
           "sr_var_note": variance_note or "measured across the trials", "skew": skew,
           "kurtosis_raw": kurt, "periods_per_year": ppy,
           "sr0_per_period": sr0, "sr0_annual": ann(sr0), "dsr": d,
           "psr_vs_0_undeflated": psr(sr, T, skew, kurt, 0.0),
           "min_trl_obs_vs_sr0": mt, "min_trl_years_vs_sr0": (mt / ppy) if ppy and mt != float("inf") else None,
           "passes_95": bool(d >= 0.95)}
    out["dsr_by_n"] = {str(n): dsr(sr, T, skew, kurt, n, sr_var) for n in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)}
    out["sentence"] = (f"Selected from {n_trials} trials: deflated Sharpe ratio {d:.4f} "
                       f"(probability the true Sharpe beats the best of {n_trials} skill-less trials, "
                       f"SR0 = {sr0:.4f} per period" + (f" = {ann(sr0):.2f} annualised" if ppy else "") + "). "
                       + ("It passes at 95%." if d >= 0.95 else
                          "It does not pass at 95%: the best result is consistent with luck across the trials."))
    return out


def from_trials(M: np.ndarray, n_trials: int | None = None) -> dict:
    """Per-period Sharpe of each column; the best one; V across trials; moments of the best.
    A column that never moves (a configuration that never traded) is a trial with Sharpe 0."""
    mu, sd = M.mean(axis=0), M.std(axis=0, ddof=1)
    flat = ~(sd > 0)
    if (flat & (mu != 0)).any():
        raise SystemExit(f"{int((flat & (mu != 0)).sum())} trial column(s) hold the same non-zero return "
                         "every period: not a return series. Check the matrix")
    sr = np.divide(mu, sd, out=np.zeros_like(mu), where=~flat)
    best = int(np.nanargmax(sr))
    x = pd.Series(M[:, best])
    n_file = M.shape[1]
    N = max(n_file, n_trials or 0)
    return {"best_column": best, "sr": float(sr[best]), "T": M.shape[0], "n_trials": N,
            "n_in_file": n_file, "n_flat": int(flat.sum()), "sr_var": float(np.var(sr, ddof=1)),
            "skew": float(x.skew()), "kurt": float(x.kurt()) + 3.0}


# --------------------------------------------------------------------------- report
def markdown(res: dict, header: str) -> str:
    a = lambda x, d=2: "n/a" if x is None else f"{x:.{d}f}"  # noqa: E731
    L = [f"## Deflated Sharpe: {header}", "", res["sentence"], "", "| Quantity | Per period | Annualised |",
         "|---|---|---|",
         f"| Best Sharpe | {res['sr_per_period']:.4f} | {a(res['sr_annual'])} |",
         f"| SR0 (expected best of N with no skill) | {res['sr0_per_period']:.4f} | {a(res['sr0_annual'])} |",
         f"| V[SR] across trials | {res['sr_var_per_period']:.3g} | {a(res['sr_var_annual'], 3)} |",
         "", f"- Trials N = {res['n_trials']}; observations T = {res['n_obs']}; skew {res['skew']:.3f}; "
             f"raw kurtosis {res['kurtosis_raw']:.3f}"
             + (f"; annualised with {res['periods_per_year']:,.6g} periods a year" if res["periods_per_year"] else
                "; no periods per year (pass --interval or --periods-per-year for annual figures)"),
         f"- V[SR]: {res['sr_var_note']}",
         f"- DSR = {res['dsr']:.4f}; undeflated PSR(SR > 0) = {res['psr_vs_0_undeflated']:.4f} "
         "(what a single-test view would say)",
         "- MinTRL to beat SR0 at 95%: " + ("never (best Sharpe is below SR0)" if res["min_trl_obs_vs_sr0"] == float("inf")
                                            else f"{res['min_trl_obs_vs_sr0']:,.0f} observations"
                                            + (f" ({res['min_trl_years_vs_sr0']:.1f} years)" if res["min_trl_years_vs_sr0"] else "")),
         "- DSR if N had been: " + ", ".join(f"{k}: {v:.3f}" for k, v in res["dsr_by_n"].items())]
    if "effective" in res:
        e = res["effective"]
        line = f"- Effective N (clustered): {e['effective_n']} ({e['method']})"
        if e.get("dsr_at_effective_n") is not None:
            line += f"; DSR at effective N = {e['dsr_at_effective_n']:.4f} (a sensitivity, not the headline)"
        L.append(line)
    for w in res.get("warnings", []):
        L.append(f"- Warning: {w}")
    return "\n".join(L)


def _per_year(args, times=None) -> float | None:
    if args.periods_per_year:
        return args.periods_per_year
    if args.interval:
        if args.interval not in qsio.INTERVAL_SECONDS:
            raise SystemExit(f"--interval {args.interval} is not one of {', '.join(qsio.INTERVAL_SECONDS)}")
        return qsio.periods_per_year(args.interval, args.calendar)
    if times is not None and len(times) > 2:
        sec = float(pd.Series(pd.to_datetime(times, utc=True)).diff().dt.total_seconds().median())
        if not sec > 0:
            return None
        for lo, hi, ppy in ((6, 8, 52.0), (27, 32, 12.0), (88, 93, 4.0)):  # calendar weeks, months,
            if lo * 86400 <= sec <= hi * 86400:                            # quarters: either calendar
                return ppy
        return qsio.periods_per_year(sec, args.calendar)
    return None


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", help="your trial matrix (Parquet/CSV): one column of per-period returns "
                   "per configuration tried, optional time column")
    p.add_argument("--time-col", default="time", help="name of the time column, if any [time]")
    p.add_argument("--n-trials", type=int, help="every configuration tried, including discarded ones")
    p.add_argument("--sr", type=float, help="best Sharpe (summary mode)")
    p.add_argument("--sr-units", choices=["annual", "period"], help="units of --sr (required with --sr)")
    p.add_argument("--n-obs", type=int, help="number of return observations T behind --sr")
    p.add_argument("--sr-var", type=float, help="variance of the trials' Sharpe ratios")
    p.add_argument("--var-units", choices=["annual", "period"], help="units of --sr-var [default: --sr-units]")
    p.add_argument("--skew", type=float, default=0.0)
    p.add_argument("--kurt", type=float, help="RAW kurtosis (normal = 3) [default 3]")
    p.add_argument("--excess-kurt", type=float, help="EXCESS kurtosis (normal = 0); converted to raw")
    p.add_argument("--interval", help="bar interval of the returns (1d, 1h, 5m...)")
    p.add_argument("--calendar", choices=["24/7", "equity"], default="24/7")
    p.add_argument("--periods-per-year", type=float)
    p.add_argument("--no-effective-n", action="store_true", help="skip clustering the trials")
    p.add_argument("--json", help="write the result as JSON here")
    args = p.parse_args(argv)
    warn: list[str] = []

    if args.sr is not None and args.input:
        raise SystemExit("pass either --input trials.parquet or --sr (summary mode), not both")
    if args.sr is not None:
        if not args.sr_units:
            raise SystemExit("say what --sr is in: --sr-units annual (with --periods-per-year) or "
                             "--sr-units period. The formulas need the per-period Sharpe.")
        if not (args.n_obs and args.n_trials):
            raise SystemExit("summary mode needs --n-obs (T) and --n-trials (every configuration tried)")
        if args.n_obs < 3 or args.n_trials < 1:
            raise SystemExit("--n-obs must be at least 3 and --n-trials at least 1")
        if args.kurt is not None and args.excess_kurt is not None:
            raise SystemExit("pass either --kurt (raw) or --excess-kurt, not both")
        ppy = _per_year(args)
        if args.sr_units == "annual" and not ppy:
            raise SystemExit("an annual Sharpe needs --periods-per-year (365 for daily 24/7 data, "
                             "252 for daily equity data) or --interval")
        sr = args.sr / math.sqrt(ppy) if args.sr_units == "annual" else args.sr
        if args.sr_units == "period" and abs(sr) > 1.0:
            warn.append(f"a per-period Sharpe of {sr} is very high: is it annualised?")
        var = args.sr_var
        if var is not None:
            if var < 0:
                raise SystemExit(f"--sr-var must be non-negative, got {var:g}")
            if (args.var_units or args.sr_units) == "annual":
                if not ppy:
                    raise SystemExit("an annual --sr-var needs --periods-per-year or --interval")
                var = var / ppy
        kurt = args.kurt if args.kurt is not None else (args.excess_kurt + 3.0 if args.excess_kurt is not None else 3.0)
        check_kurtosis(args.skew, kurt)
        res = evaluate(sr, args.n_obs, args.n_trials, var, args.skew, kurt, ppy)
        header = f"summary input, best Sharpe {args.sr} ({args.sr_units})"
    else:
        if not args.input:
            raise SystemExit("pass --input trials.parquet (T x N returns of every configuration tried), "
                             "or the summary: --sr, --sr-units, --n-obs, --n-trials")
        try:
            df, provenance = qsio.load_table(args.input, time_col=args.time_col), f"your file {args.input}"
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(str(e)) from None
        times = df[args.time_col] if args.time_col in df.columns else None
        M, notes = trial_matrix(df, args.time_col)
        warn += notes
        if M.shape[1] < 2:
            raise SystemExit("the trial matrix needs one numeric column per configuration (T x N)")
        if len(M) < 4:
            raise SystemExit(f"only {len(M)} complete rows; sample kurtosis needs at least 4")
        X = M.to_numpy(dtype=float)
        t = from_trials(X, args.n_trials)
        if args.n_trials is not None and args.n_trials < t["n_in_file"]:
            warn.append(f"--n-trials {args.n_trials} is below the {t['n_in_file']} trials in the file; "
                        f"N = {t['n_in_file']}")
        ppy = _per_year(args, times.loc[M.index] if times is not None else None)
        res = evaluate(t["sr"], t["T"], t["n_trials"], t["sr_var"], t["skew"], t["kurt"], ppy,
                       variance_note=f"measured across the {t['n_in_file']} trials in the file")
        res["best_trial"] = str(M.columns[t["best_column"]])
        if t["n_flat"]:
            warn.append(f"{t['n_flat']} trial(s) never moved (all zero): counted as trials with Sharpe 0")
        if t["n_trials"] > t["n_in_file"]:
            warn.append(f"{t['n_trials'] - t['n_in_file']} tried configurations are missing from the "
                        "file; their Sharpe ratios are assumed to vary like the ones present")
        if not args.no_effective_n:
            e = effective_trials(X)
            if e["effective_n"] < t["n_in_file"] and e.get("cluster_sr_var") is not None and math.isfinite(e["cluster_sr_var"]):
                e["dsr_at_effective_n"] = dsr(t["sr"], t["T"], t["skew"], t["kurt"], e["effective_n"], e["cluster_sr_var"])
            res["effective"] = e
        header = f"{provenance}, best trial '{res['best_trial']}' of {t['n_in_file']} in the file"
    res["warnings"] = warn
    print(markdown(res, header))
    if args.json:
        def _clean(v):
            if isinstance(v, float):
                return None if (math.isnan(v) or math.isinf(v)) else v
            if isinstance(v, dict):
                return {k: _clean(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_clean(val) for val in v]
            return v
        with open(args.json, "w") as f:
            json.dump(_clean(res), f, indent=2, default=float)
    return res


if __name__ == "__main__":
    main()
