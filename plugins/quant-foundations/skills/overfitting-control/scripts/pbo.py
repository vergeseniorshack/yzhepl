#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Probability of Backtest Overfitting by combinatorially symmetric cross-validation (CSCV).

    python pbo.py --input trials.parquet               # T x N per-period returns, one column per configuration
    python pbo.py --input trials.parquet --blocks 10 --json pbo.json

Bailey, Borwein, Lopez de Prado and Zhu (2017). The T rows are cut into S contiguous blocks (16 by
default; rows that do not divide evenly are dropped from the start). For each of the C(S, S/2) ways
to call half the blocks in-sample: pick the configuration with the best in-sample Sharpe, find its
rank out of sample, w = rank / (N + 1), logit = ln(w / (1 - w)). PBO is the share of splits where
the in-sample winner lands at or below the out-of-sample median (logit <= 0).

PBO near 0.5 means picking the in-sample best is no better than picking at random. The matrix must
hold EVERY configuration tried, including the ones you threw away: dropping losers lowers PBO.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import comb

import numpy as np

import qsio
from dsr import trial_matrix


def _block_stats(M: np.ndarray, S: int):
    T = M.shape[0]
    M = M[T % S:]
    blocks = np.split(M, S)
    n = np.array([len(b) for b in blocks], dtype=float)
    s1 = np.stack([b.sum(axis=0) for b in blocks])
    s2 = np.stack([(b ** 2).sum(axis=0) for b in blocks])
    return n, s1, s2


def _sharpe(n, s1, s2):
    """Per-period Sharpe from block sums. A configuration that did not move over the rows (never
    traded) scores 0, not NaN: np.argmax would pick a NaN as the in-sample best."""
    mean = s1 / n[:, None]
    var = (s2 - n[:, None] * mean ** 2) / (n[:, None] - 1)
    ok = var > 0
    return np.divide(mean, np.sqrt(np.where(ok, var, 1.0)), out=np.zeros_like(mean), where=ok)


def _avg_rank_of(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Average rank (1..N, ties averaged, as scipy.stats.rankdata) of values[i, idx[i]] in row i."""
    v = values[np.arange(len(idx)), idx][:, None]
    return ((values < v).sum(axis=1) + (values <= v).sum(axis=1) + 1) / 2.0


def pbo(M, S: int = 16, chunk: int = 4096) -> dict:
    """CSCV on a T x N matrix of per-period returns, performance = per-period Sharpe (ddof = 1)."""
    M = np.asarray(M, dtype=float)
    T, N = M.shape
    if S % 2 or S < 2:
        raise ValueError("S (blocks) must be an even number >= 2")
    if N < 2:
        raise ValueError("need at least 2 configurations (columns)")
    if T // S < 2:
        raise ValueError(f"{T} rows cannot fill {S} blocks of at least 2; use fewer blocks")
    n, s1, s2 = _block_stats(M, S)
    combos = list(combinations(range(S), S // 2))
    logits, is_best, oos_best = [], [], []
    for i in range(0, len(combos), chunk):
        mask = np.zeros((len(combos[i:i + chunk]), S))
        for j, c in enumerate(combos[i:i + chunk]):
            mask[j, list(c)] = 1.0
        inv = 1.0 - mask
        sr_is = _sharpe(mask @ n, mask @ s1, mask @ s2)
        sr_oos = _sharpe(inv @ n, inv @ s1, inv @ s2)
        star = np.argmax(sr_is, axis=1)
        w = _avg_rank_of(sr_oos, star) / (N + 1)
        logits.append(np.log(w / (1 - w)))
        is_best.append(sr_is[np.arange(len(star)), star])
        oos_best.append(sr_oos[np.arange(len(star)), star])
    logits, is_best, oos_best = map(np.concatenate, (logits, is_best, oos_best))
    if np.ptp(is_best) > 0:
        slope, intercept = np.polyfit(is_best, oos_best, 1)
    else:
        slope, intercept = float("nan"), float(oos_best.mean())
    return {"pbo": float((logits <= 0).mean()), "n_combinations": len(logits), "blocks": S,
            "rows_used": int(T - T % S), "rows_per_block": int(T // S), "n_configs": N,
            "logit_quantiles": {q: float(np.quantile(logits, float(q))) for q in ("0.05", "0.25", "0.5", "0.75", "0.95")},
            "degradation_slope": float(slope), "degradation_intercept": float(intercept),
            "prob_oos_loss": float((oos_best < 0).mean()),
            "mean_is_sharpe_of_selected": float(is_best.mean()),
            "mean_oos_sharpe_of_selected": float(oos_best.mean()), "logits": logits}


def markdown(res: dict, header: str) -> str:
    q = res["logit_quantiles"]
    verdict = ("selection looks overfit: the in-sample best does no better out of sample than a random pick"
               if res["pbo"] >= 0.4 else
               "selection carries some information out of sample" if res["pbo"] > 0.1 else
               "the in-sample best usually stays above the out-of-sample median")
    return "\n".join([
        f"## PBO (CSCV): {header}", "",
        f"PBO = {res['pbo']:.3f} over {res['n_combinations']:,} splits ({res['blocks']} blocks of "
        f"{res['rows_per_block']} rows, {res['n_configs']} configurations): {verdict}.", "",
        f"- Logit of the winner's out-of-sample rank: median {q['0.5']:.2f}, 5-95% [{q['0.05']:.2f}, {q['0.95']:.2f}]",
        f"- Selected configuration, mean per-period Sharpe in sample {res['mean_is_sharpe_of_selected']:.4f}, "
        f"out of sample {res['mean_oos_sharpe_of_selected']:.4f}",
        f"- Degradation slope (OOS on IS Sharpe of the selected) {res['degradation_slope']:.3f}; "
        f"P(selected loses out of sample) = {res['prob_oos_loss']:.3f}",
        "- Every configuration tried must be in the matrix; a PBO on survivors only is too low."])


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="your trial matrix (Parquet/CSV): T rows x N configurations")
    p.add_argument("--time-col", default="time", help="name of the time column, if any [time]")
    p.add_argument("--blocks", type=int, default=16, help="even number of CSCV blocks S [16]")
    p.add_argument("--json", help="write the result (with all logits) as JSON here")
    args = p.parse_args(argv)
    try:
        df = qsio.load_table(args.input, time_col=args.time_col)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from None
    M, notes = trial_matrix(df, args.time_col)  # refuses levels, index columns, epoch times
    for note in notes:
        print(f"note: {note}")
    if args.blocks < 2 or args.blocks % 2:
        raise SystemExit(f"--blocks must be an even number >= 2 (got {args.blocks})")
    if comb(args.blocks, args.blocks // 2) > 2_000_000:
        raise SystemExit(f"{args.blocks} blocks is {comb(args.blocks, args.blocks // 2):,} splits; use 16 or fewer")
    try:
        res = pbo(M.to_numpy(dtype=float), args.blocks)
    except ValueError as e:
        raise SystemExit(f"{e} (the matrix has {M.shape[0]} complete rows x {M.shape[1]} numeric columns)") from None
    print(markdown(res, f"your file {args.input}"))
    if res["rows_per_block"] < 20:
        print(f"- Warning: only {res['rows_per_block']} rows per block; the Sharpe in each half is noisy. "
              "Use fewer blocks or more data.")
    if args.json:
        out = dict(res, logits=res["logits"].tolist())
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
    return res


if __name__ == "__main__":
    main()
