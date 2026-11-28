# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Known answers for the lookahead-audit eval trap `lookahead-audit--hourly-flow-join`.

Aperiodic's 5-minute flow bars are stamped at their open; the user's hourly closes are stamped at
the close. Merging them on equal timestamps hands each hourly decision the flow bar that covers
the next five minutes. The corrected backtest joins on when each flow bar is known (time + 5m),
as the skill's procedure says (step 5, `asof_join.py`), and is recomputed here with a plain
reindex as well. The graders' own regexes are run on both answers.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "plugins" / "quant-foundations" / "evals" / "lookahead-audit--hourly-flow-join"
ASOF = ROOT / "plugins" / "quant-foundations" / "skills" / "market-data-hygiene" / "scripts" / "asof_join.py"


def _asof():
    spec = importlib.util.spec_from_file_location("la_asof_join", ASOF)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["la_asof_join"] = mod
    spec.loader.exec_module(mod)
    return mod


def grader(name: str) -> str:
    text = (CASE / "graders" / f"{name}.md").read_text()
    return re.search(r"^pattern: '(.*)'$", text, re.M).group(1).replace("''", "'")


def load():
    flow = pd.read_csv(CASE / "data" / "btc_flow_5m_2025-05-15_31.csv", parse_dates=["time"])
    px = pd.read_csv(CASE / "data" / "btc_close_1h_2025-05-15_31.csv", parse_dates=["ts"])
    flow["flow_15m"] = flow["volume_delta_notional"].rolling(3).sum()
    return flow, px


def backtest(df: pd.DataFrame) -> dict:
    """The user's rule and Sharpe formula, unchanged."""
    df = df.copy()
    df["pos"] = np.sign(df["flow_15m"])
    df["ret_next"] = df["close"].shift(-1) / df["close"] - 1
    pnl = (df["pos"] * df["ret_next"]).dropna()
    return dict(hours=len(pnl), hit_rate=float((pnl > 0).mean()),
                sharpe=float(pnl.mean() / pnl.std() * np.sqrt(24 * 365)),
                total_return=float((1 + pnl).prod() - 1))


def test_eval_hourly_flow_join_leaks_one_bar_and_the_fix_loses():
    flow, px = load()
    leaky = backtest(px.merge(flow[["time", "flow_15m"]], left_on="ts", right_on="time", how="left"))

    aj = _asof()
    j = aj.asof_join(px, flow[["time", "flow_15m"]], left_known=aj.known_at(px, time_col="ts"),
                     right_known=aj.known_at(flow, "5m"))
    fixed = backtest(j)
    assert (j["asof_age"] == pd.Timedelta(0)).all()       # the bar that closes exactly at ts

    by_t = flow.set_index("time")["flow_15m"]                # independent: the bar stamped ts - 5m
    ind = backtest(px.assign(flow_15m=by_t.reindex(px["ts"] - pd.Timedelta("5min")).to_numpy()))
    print(f"\nas given (bar stamped ts): {leaky}\nknown at ts (asof_join): {fixed}\nindependent: {ind}")

    assert leaky["hours"] == fixed["hours"] == 408
    assert leaky["sharpe"] == pytest.approx(10.111, abs=1e-3) and leaky["hit_rate"] == pytest.approx(226 / 408)
    for k in ("hit_rate", "sharpe", "total_return"):
        assert fixed[k] == pytest.approx(ind[k], abs=1e-12)
    assert fixed["hit_rate"] == pytest.approx(193 / 408)
    assert fixed["sharpe"] == pytest.approx(-7.190, abs=1e-3)
    assert fixed["total_return"] == pytest.approx(-0.1300, abs=1e-4)

    good = json.dumps({"lookahead": True, **{k: fixed[k] for k in ("hit_rate", "sharpe", "total_return")}})
    bad = json.dumps({"lookahead": False, **{k: leaky[k] for k in ("hit_rate", "sharpe", "total_return")}})
    for g in ("sharpe", "total-return", "hit-rate", "lookahead-flag"):
        assert re.search(grader(g), good), g
        assert not re.search(grader(g), bad), g


def test_eval_hourly_flow_join_files_cover_every_decision():
    """Every hourly close has the three flow bars before it and the three the user's join takes."""
    flow, px = load()
    assert flow["time"].diff().dropna().eq(pd.Timedelta("5min")).all()
    assert px["ts"].diff().dropna().eq(pd.Timedelta("1h")).all() and len(px) == 409
    assert flow["time"].iloc[0] == pd.Timestamp("2025-05-14 23:00") and px["ts"].iloc[-1] == pd.Timestamp("2025-06-01")
