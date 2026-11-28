#!/usr/bin/env python3
"""Allocation weights from a returns panel: inverse variance, inverse volatility, equal risk
contribution (ERC) and hierarchical risk parity (HRP), with the HRP variant named.

HRP variants (both single linkage on the correlation distance d = sqrt((1 - rho) / 2), quasi-
diagonal order from the dendrogram, recursive bisection with inverse-variance cluster weights):

  ldp2016  (default) Lopez de Prado (2016) as published: the clustering runs on the Euclidean
           distance between columns of d ("distance of distances", d-tilde), as the paper's text
           and its code (`sch.linkage(dist, 'single')` on the square matrix) both do. Reproduces
           the paper's Exhibit 7.
  direct   clustering on d itself. This is what skfolio configured with single linkage, Pearson
           distance, variance and optimal_ordering=False computes, and what most libraries call
           HRP. It is a different portfolio.

skfolio's default HierarchicalRiskParity (Ward linkage, optimal leaf ordering) is a third one;
--compare-skfolio prints it next to these.

Examples
  python3 allocate.py --input returns.parquet --interval 1h                     # one set of weights
  python3 allocate.py --input prices.parquet --prices --interval 1d --cov ledoit-wolf
  python3 allocate.py --input returns.parquet --interval 1h --lookback 720 --rebalance 24 --cost-bps 5

Input: wide (time + one column per asset) or long (time, asset, ret). Research only; no orders.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist, squareform

import qsio

METHODS = ("equal", "ivol", "ivp", "erc", "hrp")


# ----------------------------------------------------------------------------- estimators
def covariance(ret: np.ndarray, kind: str = "sample") -> tuple[np.ndarray, float | None]:
    """Sample covariance (ddof 1, as pandas), or Ledoit-Wolf (2004) shrinkage to a scaled identity."""
    if kind == "sample":
        return np.cov(ret, rowvar=False, ddof=1), None
    if kind == "ledoit-wolf":
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(ret)
        return lw.covariance_, float(lw.shrinkage_)
    raise ValueError("cov must be 'sample' or 'ledoit-wolf'")


def corr_from_cov(cov: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.diag(cov))
    return cov / np.outer(s, s)


# ----------------------------------------------------------------------------- allocators
def inverse_variance(cov: np.ndarray) -> np.ndarray:
    w = 1 / np.diag(cov)
    return w / w.sum()


def inverse_vol(cov: np.ndarray) -> np.ndarray:
    w = 1 / np.sqrt(np.diag(cov))
    return w / w.sum()


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance from each asset: w_i (cov w)_i / w' cov w (sums to 1)."""
    m = cov @ w
    return w * m / (w @ m)


def erc(cov: np.ndarray, budget: np.ndarray | None = None, tol: float = 1e-15, max_iter: int = 200) -> np.ndarray:
    """Equal risk contribution (Maillard, Roncalli and Teiletche 2010), long-only.

    Newton's method on the convex problem min 0.5 y' cov y - sum b_i log y_i, whose solution
    has y_i (cov y)_i = b_i; normalising y gives risk contributions proportional to b."""
    n = cov.shape[0]
    b = np.full(n, 1 / n) if budget is None else np.asarray(budget, float) / np.sum(budget)
    y = 1 / np.sqrt(np.diag(cov))
    y *= np.sqrt(1 / (y @ cov @ y))
    for _ in range(max_iter):
        g = cov @ y - b / y
        if np.max(np.abs(g)) < tol:
            break
        try:
            step = np.linalg.solve(cov + np.diag(b / y ** 2), g)
        except np.linalg.LinAlgError:  # the same unbounded case, caught earlier by some numpy builds
            break
        t = 1.0
        while np.any(y - t * step <= 0):
            t /= 2
        y = y - t * step
    w = y / y.sum()
    with np.errstate(all="ignore"):
        err = float(np.abs(risk_contributions(w, cov) - b).max())
    if not err < 1e-8:
        # A singular covariance with a long-only zero-variance mix (a hedged basket, or fewer rows
        # than assets) makes the problem unbounded: no portfolio has these risk shares.
        raise ValueError(f"ERC did not converge (risk shares off by {err:.2g}): the covariance is "
                         "singular or nearly so, e.g. one asset is a hedged mix of others or there "
                         "are too few rows; drop the redundant asset or use --cov ledoit-wolf")
    return w


def correlation_distance(corr: np.ndarray) -> np.ndarray:
    """d_ij = sqrt((1 - rho_ij) / 2), Lopez de Prado (2016) eq. in Stage 1."""
    return np.sqrt(np.clip((1 - corr) / 2, 0, None))


def hrp_linkage(corr: np.ndarray, variant: str = "ldp2016") -> np.ndarray:
    d = correlation_distance(corr)
    if variant == "ldp2016":
        return sch.linkage(pdist(d), "single")          # Euclidean distance between columns of d
    if variant == "direct":
        return sch.linkage(squareform(d, checks=False), "single")
    raise ValueError("variant must be 'ldp2016' or 'direct'")


def quasi_diag(link: np.ndarray) -> list[int]:
    """The paper's getQuasiDiag, ported to Python 3: leaves in dendrogram order."""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i, j = df0.index, df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def recursive_bisection(cov: np.ndarray, order: list[int]) -> np.ndarray:
    """The paper's getRecBipart: split the ordered list in halves; each half gets weight in inverse
    proportion to the variance of its own inverse-variance portfolio."""
    w = pd.Series(1.0, index=order)
    clusters = [list(order)]
    while clusters:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = (_cluster_var(cov, c) for c in (c0, c1))
            a = 1 - v0 / (v0 + v1)
            w[c0] *= a
            w[c1] *= 1 - a
    return w.sort_index().to_numpy()


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    c = cov[np.ix_(idx, idx)]
    ivp = inverse_variance(c)
    return float(ivp @ c @ ivp)


def hrp(cov: np.ndarray, corr: np.ndarray | None = None, variant: str = "ldp2016") -> tuple[np.ndarray, list[int]]:
    corr = corr_from_cov(cov) if corr is None else corr
    order = [int(i) for i in sch.leaves_list(hrp_linkage(corr, variant))]
    return recursive_bisection(cov, order), order


def weights(method: str, cov: np.ndarray, corr: np.ndarray | None = None, variant: str = "ldp2016") -> np.ndarray:
    n = cov.shape[0]
    if method == "equal":
        return np.full(n, 1 / n)
    if method == "ivol":
        return inverse_vol(cov)
    if method == "ivp":
        return inverse_variance(cov)
    if method == "erc":
        return erc(cov)
    if method == "hrp":
        return hrp(cov, corr, variant)[0]
    raise ValueError(f"method must be one of {METHODS}")


def skfolio_default_hrp(ret: np.ndarray) -> np.ndarray | None:
    try:
        from skfolio.optimization import HierarchicalRiskParity
    except ImportError:
        return None
    m = HierarchicalRiskParity()
    m.fit(ret)
    return np.asarray(m.weights_)


# ----------------------------------------------------------------------------- data
def load_panel(args) -> tuple[pd.DataFrame, str]:
    if not args.input:
        raise SystemExit("pass --input your_panel.parquet (or .csv)")
    t = args.time_col
    # A long panel repeats each timestamp once per asset: load_table checks it per (time, asset).
    try:
        raw = qsio.load_table(args.input, time_col=t, keys=("asset",))
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    prov = f"your file {args.input}"
    if t not in raw.columns:
        raise SystemExit(f"no time column '{t}' in {args.input}; pass --time-col. "
                         f"Columns are {list(raw.columns)}")
    prices = args.prices
    if {"asset", "ret"} <= set(raw.columns) or {"asset", "close"} <= set(raw.columns):
        val = "ret" if "ret" in raw.columns else "close"
        if val == "close" and not prices:
            print("note: long panel with 'close' and no 'ret': treating it as prices (simple returns)",
                  file=sys.stderr)
            prices = True
        df = raw.pivot(index=t, columns="asset", values=val).sort_index()
    else:
        df = raw.set_index(t).select_dtypes("number")
    if df.shape[1] < 2:
        raise SystemExit(f"{df.shape[1]} numeric asset column(s): allocation needs at least two")
    if not prices:
        vals = df.to_numpy(dtype="float64")
        if np.nanmin(vals) > 0 and np.nanmedian(vals) > 0.5:   # returns change sign; prices do not
            raise SystemExit(f"every value is positive and the median is {np.nanmedian(vals):,.4g}: "
                             "these look like prices. Pass --prices (simple returns are computed), "
                             "or give a returns panel.")
    n0 = len(df)
    holes = df.isna().mean()
    df = df.dropna()
    if len(df) < n0:
        worst = holes.sort_values(ascending=False).head(3)
        print(f"note: dropped {n0 - len(df)} of {n0} rows where an asset had no {'price' if prices else 'return'} "
              f"(most missing: {', '.join(f'{k} {v:.0%}' for k, v in worst.items())}); weights use "
              "common timestamps only. A session-traded asset next to 24/7 ones loses its nights "
              "and weekends here: say so in the report.", file=sys.stderr)
    if prices:
        df = df.pct_change(fill_method=None).iloc[1:].dropna()
    if len(df) < 3 or (getattr(args, "cov", "sample") == "sample" and len(df) < 2 * df.shape[1]):
        raise SystemExit(f"{len(df)} rows for {df.shape[1]} assets: too few for a sample covariance; "
                         "add history or use --cov ledoit-wolf (and report its shrinkage)")
    flat = [str(c) for c in df.columns if df[c].std() == 0]
    if flat:
        raise SystemExit(f"zero-variance column(s) {flat}: inverse-variance weights are undefined; "
                         "drop them (stale prices? a cash column?)")
    return df, prov


# ----------------------------------------------------------------------------- rolling backtest
def rolling(ret: pd.DataFrame, method: str, lookback: int, every: int, cov_kind: str,
            variant: str, cost_bps: float) -> dict:
    """Weights set at bar t from returns t-lookback .. t-1 only; held from bar t until the next
    rebalance (drifting with returns in between). Costs on turnover at each rebalance."""
    R = ret.to_numpy()
    n_t, n = R.shape
    if not 2 <= lookback < n_t or every < 1:
        raise SystemExit(f"--lookback {lookback} and --rebalance {every} with {n_t} rows: need "
                         "2 <= lookback < rows and rebalance >= 1")
    if cov_kind == "sample" and lookback < 2 * n:
        raise SystemExit(f"--lookback {lookback} for {n} assets: a sample covariance needs at least "
                         f"{2 * n} rows (fewer than {n + 1} make it singular, and ERC can then fail); "
                         "lengthen --lookback or use --cov ledoit-wolf")
    port, w_hist, turn = [], [], []
    w = None
    for t in range(lookback, n_t):
        if (t - lookback) % every == 0:
            cov, _ = covariance(R[t - lookback:t], cov_kind)
            if np.any(np.diag(cov) <= 0):
                flat = [str(c) for c, v in zip(ret.columns, np.diag(cov)) if v <= 0]
                raise SystemExit(f"zero variance for {flat} in the {lookback} bars before "
                                 f"{ret.index[t]}: lengthen --lookback or drop the asset")
            try:
                target = weights(method, cov, None, variant)
            except ValueError as exc:
                raise SystemExit(f"rebalance at {ret.index[t]}: {exc}") from None
            tw = float(np.abs(target - w).sum()) if w is not None else float(np.abs(target).sum())
            turn.append(tw)
            cost = tw * cost_bps / 1e4
            w = target
            w_hist.append((ret.index[t], target))
        else:
            cost = 0.0
        r = float(w @ R[t])
        port.append(r - cost)
        w = w * (1 + R[t]) / (1 + r) if 1 + r > 0 else np.zeros_like(w)  # drift
    return {"returns": pd.Series(port, index=ret.index[lookback:]), "weights": w_hist,
            "turnover_per_rebalance": float(np.mean(turn[1:])) if len(turn) > 1 else float("nan")}


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qsio.add_source_args(ap)
    ap.add_argument("--prices", action="store_true", help="the panel holds prices; use simple returns")
    ap.add_argument("--interval", choices=sorted(qsio.INTERVAL_SECONDS), required=True,
                    help="bar size, for annualising (365-day year)")
    ap.add_argument("--calendar", choices=["24/7", "equity"], default="24/7")
    ap.add_argument("--methods", default=",".join(METHODS), help=f"comma list of {METHODS}")
    ap.add_argument("--hrp-variant", choices=["ldp2016", "direct"], default="ldp2016")
    ap.add_argument("--cov", choices=["sample", "ledoit-wolf"], default="sample")
    ap.add_argument("--compare-skfolio", action="store_true", help="also print skfolio's default HRP")
    ap.add_argument("--lookback", type=int, default=0, help="rolling: bars of history per rebalance (0 = one-shot)")
    ap.add_argument("--rebalance", type=int, default=1, help="rolling: bars between rebalances")
    ap.add_argument("--cost-bps", type=float, default=0.0, help="rolling: cost per unit of turnover, bps")
    ap.add_argument("--out", default=None, help="rolling: write portfolio return series as CSV here")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.source == "aperiodic":
        raise SystemExit("allocation needs a multi-asset returns panel: pass --input with your own "
                         "panel (Aperiodic's free samples are single instruments)")
    ret, prov = load_panel(args)
    ppy = qsio.periods_per_year(args.interval, args.calendar)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown or not methods:
        raise SystemExit(f"--methods {args.methods!r}: choose from {', '.join(METHODS)}")
    assets = list(ret.columns)
    out = {"data": prov, "assets": assets, "rows": int(len(ret)), "periods_per_year": ppy,
           "cov": args.cov, "hrp_variant": args.hrp_variant}
    lines = [f"# Allocation ({len(assets)} assets, {len(ret)} rows, {args.interval} bars)", "",
             f"Data: {prov}. Annualised with {ppy:,.0f} periods a year ({args.calendar})."]

    if args.lookback:
        lines += [f"Rolling: weights at each rebalance from the previous {args.lookback} bars only, "
                  f"every {args.rebalance} bars, cost {args.cost_bps:g} bps per unit turnover.", "",
                  "| method | ann. return | ann. vol | Sharpe (rf 0) | turnover / rebalance |", "|---|---|---|---|---|"]
        out["rolling"] = {}
        series_map = {}
        for m in methods:
            r = rolling(ret, m, args.lookback, args.rebalance, args.cov, args.hrp_variant, args.cost_bps)
            p = r["returns"]
            series_map[m] = p
            mu, vol = p.mean() * ppy, p.std(ddof=1) * np.sqrt(ppy)
            sr = mu / vol if vol else float("nan")
            out["rolling"][m] = {"ann_return": mu, "ann_vol": vol, "sharpe": sr,
                                 "turnover_per_rebalance": r["turnover_per_rebalance"],
                                 "last_weights": dict(zip(assets, r["weights"][-1][1].tolist()))}
            sr_s = f"{sr:.2f}" if np.isfinite(sr) else "n/a"
            lines.append(f"| {m}{' (' + args.hrp_variant + ')' if m == 'hrp' else ''} | {mu:.2%} | {vol:.2%} | "
                         f"{sr_s} | {r['turnover_per_rebalance']:.3f} |")
        if args.out:
            pd.DataFrame(series_map).rename_axis("time").reset_index().to_csv(args.out, index=False)
            lines.append(f"\nWrote rolling portfolio returns to {args.out}.")
        lines.append("\nIn-sample statistics of one path: hand the return series to performance-metrics "
                     "and overfitting-control before comparing methods.")
    else:
        cov, shrink = covariance(ret.to_numpy(), args.cov)
        corr = corr_from_cov(cov)
        if shrink is not None:
            lines.append(f"Ledoit-Wolf shrinkage intensity: {shrink:.3f}.")
        lines.append("One-shot weights on the whole sample: in-sample. For a backtest use --lookback.")
        table = {}
        for m in methods:
            try:
                table[m] = weights(m, cov, corr, args.hrp_variant)
            except ValueError as exc:
                raise SystemExit(f"{m}: {exc}") from None
        if args.compare_skfolio and "hrp" in methods:
            sk = skfolio_default_hrp(ret.to_numpy())
            if sk is not None:
                table["hrp skfolio default"] = sk
        names = [f"{m} ({args.hrp_variant})" if m == "hrp" else m for m in table]
        lines += ["", "| asset | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for i, a in enumerate(assets):
            lines.append(f"| {a} | " + " | ".join(f"{table[m][i]:.2%}" for m in table) + " |")
        vols = {m: float(np.sqrt(w @ cov @ w * ppy)) for m, w in table.items()}
        lines.append("| ann. vol (in-sample) | " + " | ".join(f"{vols[m]:.2%}" for m in table) + " |")
        rc = {m: risk_contributions(w, cov) for m, w in table.items()}
        lines.append("| max risk share | " + " | ".join(f"{rc[m].max():.1%}" for m in table) + " |")
        if "hrp skfolio default" in table:
            gap = np.abs(table["hrp skfolio default"] - table["hrp"]).max()
            lines.append(f"\nskfolio's default HRP differs from {args.hrp_variant} by up to {gap * 100:.2f} pp per "
                         "asset: name the variant you report.")
        out["weights"] = {m: dict(zip(assets, w.tolist())) for m, w in table.items()}
        out["risk_contributions"] = {m: dict(zip(assets, v.tolist())) for m, v in rc.items()}
        out["ann_vol_in_sample"] = vols
        out["ledoit_wolf_shrinkage"] = shrink
    print("\n".join(lines))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
