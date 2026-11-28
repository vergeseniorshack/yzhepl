# free signals: https://194-242-56-10.sslip.io/m/gh
"""The eval cases of portfolio-allocation: their expected answers, computed twice.

hrp-paper is the trap: the weights its graders expect come from allocate.py (variant ldp2016) and
from a Python 3 port of the paper's own code; the 'direct' variant and skfolio 1.14's default HRP
must fail its patterns. The ERC and vol-target cases' numbers are checked the same way.
Offline. Run with -s to see the numbers.
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.cluster.hierarchy as sch

import allocate
import vol_target

EVALS = Path(__file__).resolve().parents[1] / "plugins" / "quant-portfolio-risk" / "evals"
EXHIBIT7_HRP = np.array([7.00, 7.59, 10.84, 19.03, 9.72, 10.19, 6.62, 9.10, 7.12, 12.79])


def grader_pattern(case: str, grader: str) -> re.Pattern:
    """The `pattern:` of a regex grader (a single-quoted YAML scalar)."""
    text = (EVALS / case / "graders" / f"{grader}.md").read_text()
    line = next(x for x in text.splitlines() if x.startswith("pattern:"))
    value = line.split(":", 1)[1].strip()
    assert value[0] == value[-1] == "'", "patterns are single-quoted YAML"
    return re.compile(value[1:-1].replace("''", "'"))


def prompt_returns(case: str) -> pd.DataFrame:
    """Run the generator snippet in the case's prompt (seeded; numpy and pandas only)."""
    text = (EVALS / case / "prompt.md").read_text()
    code = text.split("```python\n", 1)[1].split("```", 1)[0]
    scope: dict = {}
    exec(code, scope)  # noqa: S102 - the case's own seeded generator
    return scope.get("returns", scope.get("r"))


# ------------------------------------------------- the paper's code (Lopez de Prado 2016), ported
def _paper_quasi_diag(link):
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    n = link[-1, 3]
    while sort_ix.max() >= n:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= n]
        i, j = df0.index, df0.values - n
        sort_ix[i] = link[j, 0]
        sort_ix = pd.concat([sort_ix, pd.Series(link[j, 1], index=i + 1)]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _paper_cluster_var(cov, items):
    c = cov.loc[items, items]
    ivp = 1 / np.diag(c)
    ivp /= ivp.sum()
    return float(ivp @ c.to_numpy() @ ivp)


def _paper_rec_bipart(cov, sort_ix):
    w = pd.Series(1.0, index=sort_ix)
    c_items = [sort_ix]
    while len(c_items) > 0:
        c_items = [i[j:k] for i in c_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
        for i in range(0, len(c_items), 2):
            a, b = c_items[i], c_items[i + 1]
            va, vb = _paper_cluster_var(cov, a), _paper_cluster_var(cov, b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
    return w


def _paper_hrp(x: pd.DataFrame) -> pd.Series:
    cov, corr = x.cov(), x.corr()
    dist = ((1 - corr) / 2.0) ** 0.5
    with warnings.catch_warnings():             # scipy warns that it looks like a distance matrix:
        warnings.simplefilter("ignore")         # the paper's code passes it as observations anyway
        link = sch.linkage(dist, "single")
    order = corr.index[_paper_quasi_diag(link)].tolist()
    return _paper_rec_bipart(cov, order).sort_index()


def test_hrp_paper_trap():
    """portfolio-allocation--hrp-paper: the paper's weights, not 'direct' and not skfolio's default."""
    case = "portfolio-allocation--hrp-paper"
    x = prompt_returns(case)
    cov, corr = x.cov().to_numpy(), x.corr().to_numpy()
    w, order = allocate.hrp(cov, corr, "ldp2016")
    paper = _paper_hrp(x).to_numpy()
    direct, _ = allocate.hrp(cov, corr, "direct")
    print("ldp2016 (%):", np.round(w * 100, 4).tolist(), "| paper's code max gap",
          f"{np.abs(w - paper).max():.1e}", "| Exhibit 7 max gap", f"{np.abs(w * 100 - EXHIBIT7_HRP).max():.4f} pp")
    print("direct (%):", np.round(direct * 100, 2).tolist())
    assert np.abs(w - paper).max() < 1e-12
    assert np.abs(w * 100 - EXHIBIT7_HRP).max() < 0.0042
    assert round(w[3] * 100, 4) == 19.0291 and round(w[9] * 100, 4) == 12.7903
    assert round(direct[3] * 100, 2) == 13.09 and round(direct[9] * 100, 2) == 4.96

    a4, a10 = grader_pattern(case, "asset-4"), grader_pattern(case, "asset-10")
    good = json.dumps({str(i + 1): round(v * 100, 2) for i, v in enumerate(w)})
    exhibit = json.dumps({str(i + 1): v for i, v in enumerate(EXHIBIT7_HRP)})
    bad = json.dumps({str(i + 1): round(v * 100, 2) for i, v in enumerate(direct)})
    assert a4.search(good) and a10.search(good) and a4.search(exhibit) and a10.search(exhibit)
    assert not a4.search(bad) and not a10.search(bad)

    pytest.importorskip("skfolio")
    sk = allocate.skfolio_default_hrp(x.to_numpy())
    print("skfolio 1.14 default HRP (Ward, optimal leaf ordering) (%):", np.round(sk * 100, 2).tolist())
    assert round(sk[3] * 100, 2) == 11.58 and round(sk[9] * 100, 2) == 5.57
    sk_json = json.dumps({str(i + 1): round(v * 100, 2) for i, v in enumerate(sk)})
    assert not a4.search(sk_json) and not a10.search(sk_json)


def test_erc_case_weights():
    """portfolio-allocation--erc: 20/40/80% vols, correlations 0.5, 0.2, 0.3."""
    vol = np.array([0.2, 0.4, 0.8])
    rho = np.array([[1, 0.5, 0.2], [0.5, 1, 0.3], [0.2, 0.3, 1]])
    cov = np.outer(vol, vol) * rho
    w = allocate.erc(cov)
    rc = allocate.risk_contributions(w, cov)
    # independent: the fixed point w_i (cov w)_i = constant, iterated as w <- sqrt(w / (cov w))
    v = np.ones(3) / 3
    for _ in range(5000):
        v = np.sqrt(v / (cov @ v))
        v /= v.sum()
    print("ERC (%):", np.round(w * 100, 2).tolist(), "risk shares", np.round(rc, 6).tolist(),
          "| fixed point", np.round(v * 100, 2).tolist(), "| inverse vol", np.round(allocate.inverse_vol(cov) * 100, 2).tolist())
    assert np.abs(w - v).max() < 1e-9 and np.abs(rc - 1 / 3).max() < 1e-12
    assert np.round(w * 100, 2).tolist() == [57.26, 27.27, 15.47]
    assert np.round(allocate.inverse_vol(cov) * 100, 2).tolist() == [57.14, 28.57, 14.29]


def _vol_target(r: np.ndarray, same_day: bool, ppy: float) -> tuple[float, float]:
    """Realised vol and Sharpe of the scaled series, sized and annualised with ppy days."""
    s = pd.Series(r).rolling(30).std()
    if not same_day:
        s = s.shift(1)
    lev = np.minimum(0.20 / np.sqrt(ppy) / s, 3.0)
    p = (lev * r).dropna()
    return float(p.std() * np.sqrt(ppy)), float(p.mean() / p.std() * np.sqrt(ppy))


def test_vol_target_daily_case_numbers():
    """portfolio-allocation--vol-target-daily: past-only 30-day vol, 365 days, cap 3."""
    case = "portfolio-allocation--vol-target-daily"
    text = (EVALS / case / "prompt.md").read_text()
    code = text.split("```python\n", 1)[1].split("```", 1)[0]
    code = code.replace('.to_csv("btc_daily_returns.csv", index=False)', "")
    scope: dict = {}
    exec(code.replace("pd.DataFrame(", "df = pd.DataFrame(", 1), scope)  # noqa: S102
    r = scope["df"]["ret"].to_numpy()
    right = _vol_target(r, False, 365)
    same = _vol_target(r, True, 365)
    wrong252 = _vol_target(r, False, 252)
    print(f"vol target: past-only vol {right[0]:.2%} Sharpe {right[1]:.2f}; same-day {same[0]:.2%} "
          f"{same[1]:+.2f}; 252-day Sharpe {wrong252[1]:.2f}")
    assert round(right[0], 3) == 0.242 and round(right[1], 2) == -0.19
    assert abs(same[0] - 0.203) < 0.001 and round(same[1], 2) == 0.22      # "about 20.3%" (20.25)
    assert round(wrong252[1], 2) == -0.16
    # vol_target.py --window 30 is the user's estimator, past-only: the same numbers
    rr = pd.Series(r, index=scope["df"]["date"])
    vt = vol_target.run(rr, 0.20, 365, 0, 3.0, 0, 0, window=30)
    la = vol_target.run(rr, 0.20, 365, 0, 3.0, 0, 0, window=30, same_bar=True)
    print(f"vol_target.py --window 30: {vt['realised_vol']:.2%} Sharpe {vt['sharpe']:.2f}; look-ahead "
          f"{la['realised_vol']:.2%} {la['sharpe']:+.2f}")
    assert abs(vt["realised_vol"] - right[0]) < 1e-12 and abs(vt["sharpe"] - right[1]) < 1e-12
    assert abs(la["realised_vol"] - same[0]) < 0.001 and round(la["sharpe"], 2) == 0.22  # warm-up 1 bar longer
