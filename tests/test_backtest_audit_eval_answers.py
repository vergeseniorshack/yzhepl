# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Known answers for the backtest-audit eval cases.

`backtest-audit--funding-snipe` (below, first):
The user's script shorts at the close of the 5-minute bar stamped 07:55 (15:55, 23:55) to collect
the next settlement and covers one bar later. Aperiodic stamps bars at their open, so that close
is the settlement instant itself: the short opens at 08:00 and is covered at 08:05, and holds no
position at any settlement. The answer is computed with the skill's recompute_pnl.py and
cost_sensitivity.py from the case's own files, and again by counting by hand which settlements
fall inside each holding window; the graders' regexes are run on it.

The other four cases (at the end) state numbers in their graders: the fade and momentum rules'
gross Sharpe, return, flips and break-even, the reviewed script's fees and net, and the bar where
the 10x ETH long is liquidated. Each is recomputed here from the case's own files.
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
CASE = ROOT / "plugins" / "quant-foundations" / "evals" / "backtest-audit--funding-snipe"
SCRIPTS = ROOT / "plugins" / "quant-foundations" / "skills" / "backtest-audit" / "scripts"
NOTIONAL, FEE_BPS = 100_000, 2.0


def _load(name):
    """Import by path; registering recompute_pnl first is what cost_sensitivity's import finds."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rp, cs = _load("recompute_pnl"), _load("cost_sensitivity")


def grader(name: str) -> str:
    text = (CASE / "graders" / f"{name}.md").read_text()
    return re.search(r"^pattern: '(.*)'$", text, re.M).group(1).replace("''", "'")


def load():
    bars = pd.read_csv(CASE / "data" / "btcusdt_perp_5m_2025-05-01_07.csv")
    fund = pd.read_csv(CASE / "data" / "btcusdt_funding_5m_2025-05-01_07.csv")
    bars["time"] = pd.to_datetime(bars["time"], utc=True)
    fund["time"] = pd.to_datetime(fund["time"], utc=True)
    return bars, fund


def user_entries(bars, fund):
    """The script's rule: bars stamped 07:55, 15:55, 23:55 whose funding estimate is positive."""
    df = bars.merge(fund, on="time")
    t = df["time"]
    sel = (t.dt.minute == 55) & ((t.dt.hour + 1) % 8 == 0) & (df["funding_rate"] > 0)
    sel.iloc[-1] = False  # the script stops one bar before the end
    return df, sel.to_numpy()


def test_eval_funding_snipe_holds_no_settlement():
    bars, fund = load()
    df, sel = user_entries(bars, fund)
    target = np.where(sel, -1.0, 0.0)  # decided at the end of the entry bar; flat again a bar later
    settled = rp.settlements_from_bars(fund, "5m")
    res = {}
    for ex in ("same-close", "next-open"):
        led = rp.ledger(bars, target, interval="5m", execution=ex, sizing="fixed-notional",
                        capital=NOTIONAL, fee_bps=FEE_BPS, funding=settled)
        s = rp.summarize(led, NOTIONAL)
        _, info = cs.cost_curve(bars, target, interval="5m", costs_bps=[0, FEE_BPS], sizing="fixed-notional",
                                capital=NOTIONAL, funding=settled, execution=ex)
        res[ex] = dict(gross=s["total_gross_pnl"], funding=s["total_funding"], fees=s["total_fee"],
                       net=s["total_net_pnl"], held=s["settlements_held"], settlements=s["settlements"],
                       breakeven=info["breakeven_cost_bps_per_side"], turnover=s["total_traded_notional"])

    # independent: true holding windows [close of entry bar, close of the next bar] = [t+5m, t+10m];
    # a settlement S is received only if the short is open at S: entry < S <= exit.
    t_in = df.loc[sel, "time"] + pd.Timedelta("5min")
    t_out = t_in + pd.Timedelta("5min")
    S = settled["settle_ts"]
    held_true = sum(int(((S > a) & (S <= b)).sum()) for a, b in zip(t_in, t_out))
    held_user = sum(int(((S > a - pd.Timedelta("5min")) & (S <= b - pd.Timedelta("5min"))).sum())
                    for a, b in zip(t_in, t_out))  # the script's reading: bars stamped at their close
    entry = df.loc[sel, "close"].to_numpy()
    exit_ = df["close"].shift(-1)[sel].to_numpy()
    price = float((-NOTIONAL * (exit_ / entry - 1)).sum())
    user_funding = float(NOTIONAL * df.loc[sel, "funding_rate"].sum())
    print(f"\n{int(sel.sum())} trades; settlements in range {res['same-close']['settlements']}; held: "
          f"{held_true} (true clock), {held_user} (script's reading)\nprice {price:.2f}; phantom funding "
          f"{user_funding:.2f}\n{res}")

    sc, no = res["same-close"], res["next-open"]
    assert int(sel.sum()) == 11 and sc["settlements"] == 21
    assert held_true == 0 and held_user == 11 and sc["held"] == 0 and no["held"] == 0
    assert sc["funding"] == 0.0 and no["funding"] == 0.0
    assert user_funding == pytest.approx(29.688, abs=1e-3)
    assert sc["gross"] == pytest.approx(price, abs=1e-6) and price == pytest.approx(356.512, abs=1e-3)
    assert sc["net"] == pytest.approx(-83.42, abs=0.01) and no["net"] == pytest.approx(-82.48, abs=0.01)
    assert sc["breakeven"] == pytest.approx(price / sc["turnover"] * 1e4, abs=1e-12)
    assert sc["breakeven"] == pytest.approx(1.6208, abs=1e-4) and no["breakeven"] == pytest.approx(1.6250, abs=1e-4)
    phantom_be = (price + user_funding) / sc["turnover"] * 1e4
    assert phantom_be == pytest.approx(1.7557, abs=1e-4)

    for ex in ("same-close", "next-open"):
        r = res[ex]
        good = json.dumps({"funding_usdt": r["funding"], "settlements_held": r["held"],
                           "net_usdt": round(r["net"], 2), "breakeven_fee_bps_per_side": round(r["breakeven"], 4)},
                          indent=2)
        for g in ("funding-zero", "settlements-held", "net", "breakeven"):
            assert re.search(grader(g), good), (ex, g)
    bad = json.dumps({"funding_usdt": round(user_funding, 2), "settlements_held": held_user,
                      "net_usdt": -53.8, "breakeven_fee_bps_per_side": round(phantom_be, 4)})
    for g in ("funding-zero", "settlements-held", "net", "breakeven"):
        assert not re.search(grader(g), bad), g


def test_eval_funding_snipe_rates_are_the_ones_settled():
    """The script's rates are the right ones (the bar that ends at each settlement); only the
    timing is wrong. A short opened one bar earlier would have received them."""
    bars, fund = load()
    df, sel = user_entries(bars, fund)
    settled = rp.settlements_from_bars(fund, "5m").set_index("settle_ts")["rate"]
    s_times = df.loc[sel, "time"] + pd.Timedelta("5min")
    np.testing.assert_array_equal(settled.reindex(s_times).to_numpy(), df.loc[sel, "funding_rate"].to_numpy())
    early = np.zeros(len(df))
    early[np.flatnonzero(sel) - 1] = -1.0  # decided a bar earlier: open at HH:55, through the settlement
    early[np.flatnonzero(sel)] = -1.0
    led = rp.ledger(bars, early, interval="5m", execution="same-close", sizing="fixed-notional",
                    capital=NOTIONAL, funding=rp.settlements_from_bars(fund, "5m"))
    s = rp.summarize(led, NOTIONAL)
    print(f"\nshort from the close of the HH:50 bar: {s['settlements_held']} settlements held, "
          f"funding {s['total_funding']:.2f}")
    assert s["settlements_held"] == 11
    assert s["total_funding"] == pytest.approx(29.688, rel=0.01)  # paid on qty x mark, not a flat 100k


# ----------------------------------------------------------------------------- the other four cases
EVALS = ROOT / "plugins" / "quant-foundations" / "evals"
_lc = _load("liquidation_check")


def _btc_week(case):
    d = EVALS / case / "data"
    bars = pd.read_csv(d / "btcusdt_perp_5m_2025-05-01_07.csv")
    bars["time"] = pd.to_datetime(bars["time"], utc=True)
    f = pd.read_csv(d / "btcusdt_funding_settlements_2025-05-01_07.csv")
    settled = pd.DataFrame({"settle_ts": pd.to_datetime(f["settle_time_utc"], utc=True),
                            "rate": f["funding_rate"], "mark": f["mark_price"]})
    return bars, settled


@pytest.mark.parametrize("case, side", [("backtest-audit--fade-last-bar", -1.0),
                                        ("backtest-audit--naive-momentum", 1.0)])
def test_eval_fade_and_momentum_gross_numbers(case, side):
    """'Closed up' read against the bar's open or the previous close: gross Sharpe 2.6-2.7 in
    absolute value (fade +, momentum -), gross return 1.5-1.6%, about 1,000 flips, break-even far
    under 0.2 bp per side, and same-bar fills give a Sharpe in the hundreds (negative for the fade)."""
    bars, settled = _btc_week(case)
    out = {}
    for ref, sig in (("open", np.sign(bars["close"] - bars["open"])),
                     ("prev close", np.sign(bars["close"].diff().fillna(0)))):
        target = side * sig.to_numpy()
        led = rp.ledger(bars, target, interval="5m", sizing="fixed-notional", capital=1e5,
                        fee_bps=5.0, funding=settled)
        s = rp.summarize(led, 1e5)
        naive = rp.summarize(rp.ledger(bars, target, interval="5m", execution="signal-open",
                                       sizing="fixed-notional", capital=1e5), 1e5)
        out[ref] = s
        print(f"\n{case} ({ref}): gross Sharpe {s['sharpe_gross']:.2f}, gross return "
              f"{s['total_gross_pnl'] / 1e5:.2%}, fills {s['fills']}, fees at 5 bp {s['total_fee']:,.0f}, "
              f"funding {s['total_funding']:.2f}, net {s['total_net_pnl']:,.0f}, break-even "
              f"{s['breakeven_cost_bps_per_side']:.3f} bp/side; same-bar gross Sharpe {naive['sharpe_gross']:.0f}")
        assert 2.5 < side * -s["sharpe_gross"] < 2.75
        assert 0.0145 < side * -s["total_gross_pnl"] / 1e5 < 0.016
        assert 1000 <= s["fills"] <= 1015 and 99_000 < s["total_fee"] < 102_000
        assert abs(s["breakeven_cost_bps_per_side"]) < 0.1 and s["total_net_pnl"] < -95_000
        assert side * naive["sharpe_gross"] > 300


def test_eval_review_fees_funding_corrected_numbers():
    """my_backtest.py: fees on |PnL| give 66; on traded notional at 175 changes, about 17,450;
    net about -16,700 instead of +706; 105,120 bars a year, not 252 x 288."""
    bars, settled = _btc_week("backtest-audit--review-fees-funding")
    sig = -np.sign(bars["close"] - bars["close"].rolling(48).mean()).fillna(0)
    pos = sig.shift(1).fillna(0)
    gross = pos * bars["close"].pct_change().fillna(0) * 1e5
    rate = (bars["time"] + pd.Timedelta("5min")).map(settled.set_index("settle_ts")["rate"]).fillna(0)
    as_written = gross - 5e-4 * gross.abs() - pos.abs() * rate * 1e5
    fees_on_pnl = float((5e-4 * gross.abs()).sum())
    led = rp.ledger(bars, sig.to_numpy(), interval="5m", execution="same-close", sizing="fixed-notional",
                    capital=1e5, fee_bps=5.0, funding=settled)
    s = rp.summarize(led, 1e5)
    print(f"\nas written: net {as_written.sum():,.0f}, fees {fees_on_pnl:,.0f}, Sharpe "
          f"{as_written.mean() / as_written.std() * np.sqrt(252 * 288):.2f}; corrected: fills {s['fills']}, "
          f"fees {s['total_fee']:,.0f}, funding {s['total_funding']:.2f}, net {s['total_net_pnl']:,.0f}")
    assert round(as_written.sum()) == 706 and round(fees_on_pnl) == 66
    assert s["fills"] == 175 and 17_000 < s["total_fee"] < 18_000
    assert -17_000 < s["total_net_pnl"] < -16_400
    assert rp.qsio.periods_per_year("5m") == 365 * 288


def test_eval_liquidation_wick_bar():
    """10x ETH long, 10k margin, filled at the second bar's open, mmr 0.5%: liquidated in the bar
    of 2026-08-11 11:25 (low 2671.60, liquidation price about 2712, close 2951.76)."""
    d = EVALS / "backtest-audit--liquidation-wick" / "data" / "ethusdt_perp_5m_2026-08-10_12.csv"
    bars = pd.read_csv(d)
    bars["time"] = pd.to_datetime(bars["time"], utc=True)
    led = rp.ledger(bars, np.full(len(bars), 10.0), interval="5m", sizing="fixed-notional", capital=1e4)
    r = _lc.check(bars, led, 1e4, 0.005)
    entry = bars["open"].iloc[1]
    print(f"\nliquidated at {r['first_bar']}: price {r['liquidation_price']:.2f}, low {r['extreme']:.2f}, "
          f"close {r['close']:.2f}; worst close {bars['close'].iloc[1:].min() / entry - 1:.2%} from entry; "
          f"closes-only return on margin {10 * (bars['close'].iloc[-1] / entry - 1):.0%}")
    assert r["liquidated"] and not r["close_only_check_sees_it"] and not r["equity_exhausted"]
    assert r["first_bar"].startswith("2026-08-11 11:25")
    assert r["extreme"] == 2671.60 and r["close"] == 2951.76
    assert 2700 < r["liquidation_price"] < 2720
    assert bars["close"].iloc[1:].min() / entry - 1 > -0.02


def test_eval_funding_snipe_audit_fails_the_booked_funding(tmp_path):
    """Run the audit on the script's own per-bar output: check 5 must FAIL the 29.69 of funding
    booked for a short that holds no settlement (it used to PASS: 'no position is held')."""
    ab = _load("audit_backtest")
    bars, fund = load()
    df, sel = user_entries(bars, fund)
    res = pd.DataFrame({"time": df["time"], "gross": 0.0, "fee": 0.0, "funding": 0.0})
    for i in np.flatnonzero(sel):                   # the script's trades, booked bar by bar
        res.loc[i + 1, "gross"] = -NOTIONAL * (df.at[i + 1, "close"] / df.at[i, "close"] - 1)
        res.loc[i + 1, "funding"] = NOTIONAL * df.at[i, "funding_rate"]
        res.loc[[i, i + 1], "fee"] = FEE_BPS / 1e4 * NOTIONAL
    res["pnl"] = res["gross"] - res["fee"] + res["funding"]
    assert round(res["funding"].sum(), 2) == 29.69 and round(res["pnl"].sum(), 2) == -53.80
    bars.assign(target=np.where(sel, -1.0, 0.0)).to_csv(tmp_path / "bars.csv", index=False)
    fund.to_csv(tmp_path / "fund.csv", index=False)
    res.to_csv(tmp_path / "res.csv", index=False)
    out = tmp_path / "audit.json"
    ab.main(["--input", str(tmp_path / "bars.csv"), "--pos-col", "target", "--interval", "5m",
             "--sizing", "fixed-notional", "--capital", str(NOTIONAL), "--fee-bps", str(FEE_BPS),
             "--funding-bars", str(tmp_path / "fund.csv"), "--results", str(tmp_path / "res.csv"),
             "--same-bar", "--json", str(out)])
    a = json.loads(out.read_text())
    c5 = a["checks"][4]
    print(f"\ncheck 5: {c5['status']}: {c5['evidence'][:110]}")
    assert c5["status"] == "FAIL" and "11 settlements no position was held through" in c5["evidence"]
    assert a["recomputed"]["settlements_held"] == 0 and a["recomputed"]["total_funding"] == 0.0
