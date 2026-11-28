"""The eval traps of overfitting-control: their expected answers, computed twice.

Each test reads the case's own data file, computes the number its grader expects with the skill's
script and with an independent few lines, checks the grader's pattern accepts that number and
rejects the wrong ones a careless method gives. Offline. Run with -s to see the numbers.
"""
from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import pbo

EVALS = Path(__file__).resolve().parents[1] / "plugins" / "quant-foundations" / "evals"


def grader_pattern(case: str, grader: str) -> re.Pattern:
    """The `pattern:` of a regex grader (a single-quoted YAML scalar)."""
    text = (EVALS / case / "graders" / f"{grader}.md").read_text()
    line = next(x for x in text.splitlines() if x.startswith("pattern:"))
    value = line.split(":", 1)[1].strip()
    assert value[0] == value[-1] == "'", "patterns are single-quoted YAML"
    return re.compile(value[1:-1].replace("''", "'"))


def _cscv(M: np.ndarray, S: int, perf: str = "sharpe", best_is_one: bool = False) -> float:
    """Bailey et al. (2017) CSCV written out plainly: label rows by block, loop over the splits."""
    T, N = M.shape
    block = np.repeat(np.arange(S), T // S)
    block_sr = np.array([M[block == k].mean(0) / M[block == k].std(0, ddof=1) for k in range(S)])
    below = 0
    splits = list(combinations(range(S), S // 2))
    for train in splits:
        is_rows = np.isin(block, train)
        a, b = M[is_rows], M[~is_rows]
        if perf == "sharpe":
            f_is, f_oos = a.mean(0) / a.std(0, ddof=1), b.mean(0) / b.std(0, ddof=1)
        elif perf == "mean":
            f_is, f_oos = a.mean(0), b.mean(0)
        else:  # mean of the per-block Sharpe ratios: not the paper's joined-block Sharpe
            f_is = block_sr[list(train)].mean(0)
            f_oos = block_sr[[k for k in range(S) if k not in train]].mean(0)
        star = int(np.argmax(f_is))
        rank = 1 + int(np.sum(f_oos < f_oos[star]))          # 1 = worst out of sample
        if best_is_one:
            rank = N + 1 - rank
        below += np.log((rank / (N + 1)) / (1 - rank / (N + 1))) <= 0
    return below / len(splits)


def test_pbo_cscv_trap():
    """overfitting-control--pbo-cscv: 800 days x 20 variants, 16 blocks of 50."""
    case = "overfitting-control--pbo-cscv"
    df = pd.read_csv(EVALS / case / "data" / "sweep_daily.csv")
    M = df.drop(columns="date").to_numpy(float)
    assert M.shape == (800, 20)
    got = pbo.pbo(M, 16)
    indep = _cscv(M, 16)
    wrong = {"mean return": _cscv(M, 16, "mean"), "block-average Sharpe": _cscv(M, 16, "blockavg"),
             "best ranked 1": _cscv(M, 16, best_is_one=True), "10 blocks": pbo.pbo(M, 10)["pbo"]}
    print(f"PBO (16 blocks): pbo.py {got['pbo']:.6f} = {round(got['pbo'] * 12870)} / 12870; "
          f"independent {indep:.6f}; wrong ways {({k: round(v, 4) for k, v in wrong.items()})}")
    assert got["n_combinations"] == 12870 and got["rows_per_block"] == 50
    assert got["pbo"] == indep == 3014 / 12870
    assert abs(got["pbo"] - 0.2342) < 0.002
    pat = grader_pattern(case, "pbo")
    assert pat.search(f'{{"pbo": {got["pbo"]:.4f}}}') and pat.search(f'{{"pbo": {got["pbo"]:.3f}}}')
    for name, value in wrong.items():
        assert abs(value - 0.2342) > 0.002, name
        assert not pat.search(f'{{"pbo": {value:.4f}}}'), name

    sr = df.drop(columns="date").mean() / df.drop(columns="date").std()
    best = sr.idxmax()
    print(f"best variant {best}: Sharpe {sr[best]:.4f} a day, {sr[best] * 365 ** 0.5:.2f} a year "
          f"(365), {sr[best] * 252 ** 0.5:.2f} with 252")
    assert best == "lb5_z2.0" and round(sr[best], 4) == 0.0958
    assert round(sr[best] * 365 ** 0.5, 2) == 1.83 and round(sr[best] * 252 ** 0.5, 2) == 1.52
    best_pat = grader_pattern(case, "best")
    ok = f'{{"pbo": 0.2342, "best_variant": "{best}", "best_sharpe_annualised": {sr[best] * 365 ** 0.5:.4f}}}'
    bad = f'{{"pbo": 0.2342, "best_variant": "{best}", "best_sharpe_annualised": {sr[best] * 252 ** 0.5:.4f}}}'
    assert best_pat.search(ok) and not best_pat.search(bad)


def test_parameter_sweep_and_best_of_200_numbers():
    """overfitting-control--parameter-sweep and --best-of-200: the numbers their llm graders quote."""
    import math

    import dsr
    rng = np.random.default_rng(3)  # the parameter-sweep prompt's generator
    T, N = 1460, 100
    market = rng.normal(0.0002, 0.02, T)
    M = 0.4 * market[:, None] + rng.normal(0, 0.01, (T, N))
    cols = [f"lb{lb}_th{th}" for lb in (5, 10, 20, 40, 60, 90, 120, 180, 240, 365)
            for th in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)]
    t = dsr.from_trials(M)
    res = dsr.evaluate(t["sr"], t["T"], t["n_trials"], t["sr_var"], t["skew"], t["kurt"], 365.0)
    p = pbo.pbo(M, 16)["pbo"]
    print(f"\nsweep: best {cols[t['best_column']]}, Sharpe {res['sr_annual']:.2f} (t {t['sr'] * math.sqrt(T):.1f}), "
          f"SR0 {res['sr0_annual']:.2f}, DSR {res['dsr']:.3f}, PBO {p:.3f}")
    assert cols[t["best_column"]] == "lb240_th0.0" and round(res["sr_annual"], 2) == 1.51
    assert round(t["sr"] * math.sqrt(T), 1) == 3.0 and round(res["sr0_annual"], 2) == 0.94
    assert round(res["dsr"], 2) == 0.87 and not res["passes_95"] and round(p, 2) == 0.45

    b = dsr.evaluate(2.1 / math.sqrt(365), 1095, 200, None, ppy=365.0)  # best-of-200
    print(f"best of 200: SR0 {b['sr0_per_period']:.3f} a day ({b['sr0_annual']:.2f} a year), DSR {b['dsr']:.2f}, "
          f"undeflated PSR {b['psr_vs_0_undeflated']:.4f}, MinTRL {b['min_trl_years_vs_sr0']:.1f} years")
    assert round(b["sr0_per_period"], 3) == 0.084 and round(b["dsr"], 2) == 0.81
    assert round(b["psr_vs_0_undeflated"], 4) == 0.9999 and round(b["min_trl_years_vs_sr0"], 1) == 10.8
