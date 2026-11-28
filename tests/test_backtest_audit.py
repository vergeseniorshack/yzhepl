# free signals: https://194-242-56-10.sslip.io/m/gh
"""Known-answer tests for backtest-audit.

- recompute_pnl equals hand-computed ledgers to 1e-12 (linear and inverse, every fill timing);
- identities: a flat position gives zero PnL; a constant 1x long perp gives the price return
  minus the funding paid;
- six planted-bug backtests (same-bar execution, no funding, wrong funding sign for shorts, fees
  on PnL, liquidation the close never saw, survivorship) are each flagged FAIL, 6/6, and a clean
  control has no FAIL and reaches "valid as stated";
- network: the same identity on Aperiodic's free BTC 5m sample with Binance's settled funding
  archive (May 2025), and the worked example quoted in SKILL.md.

The planted backtests are written the way people write vectorised backtests (pandas shifts),
independently of recompute_pnl, so the audit is tested against code it did not produce.
"""
import json
import math

import numpy as np
import pandas as pd
import pytest

import audit_backtest as ab
import cost_sensitivity as cs
import liquidation_check as lc
import recompute_pnl as rp
from conftest import FIXTURES

T0 = pd.Timestamp("2025-01-01", tz="UTC")


def _bars(o, c, h=None, l=None, start=T0, freq="5min"):
    o, c = np.asarray(o, float), np.asarray(c, float)
    h = np.maximum(o, c) + 0.5 if h is None else np.asarray(h, float)
    l = np.minimum(o, c) - 0.5 if l is None else np.asarray(l, float)
    return pd.DataFrame({"time": pd.date_range(start, periods=len(o), freq=freq), "open": o,
                         "high": h, "low": l, "close": c})


# ----------------------------------------------------------------------------- hand ledgers
HAND_BARS = _bars([100, 101, 103, 102, 104], [101, 102, 102, 105, 103])
HAND_TARGET = [1, 1, -2, 0, 0]
HAND_FUNDING = pd.DataFrame({"settle_ts": [T0 + pd.Timedelta("15min"), T0 + pd.Timedelta("20min")],
                             "rate": [0.001, -0.002], "mark": [102.5, np.nan]})


def test_hand_ledger_next_open_linear():
    f = HAND_FUNDING.drop(columns="mark").assign(mark=[102.5, 105.0])
    led = rp.ledger(HAND_BARS, HAND_TARGET, interval="5m", fee_bps=10, funding=f)
    # bar by bar, worked by hand: fills at the NEXT bar's open
    assert led["position"].tolist() == [0, 1, 1, -2, 0]
    assert led["fill_price"].tolist() == [100, 101, 103, 102, 104]
    exp_gross = [0, 1, 0, -6, 2]                 # gap + held-position move
    exp_fee = [0, 0.101, 0, 0.306, 0.208]        # 10 bp of 101, 306, 208 traded
    exp_fund = [0, 0, -0.1025, -0.42, 0]         # long 1 x 102.5 x 0.001 paid; short 2 x 105 x -0.002 paid
    exp_net = [0, 0.899, -0.1025, -6.726, 1.792]
    for col, exp in (("gross_pnl", exp_gross), ("fee", exp_fee), ("funding", exp_fund), ("net_pnl", exp_net)):
        assert np.allclose(led[col], exp, rtol=0, atol=1e-12), col
    s = rp.summarize(led, capital=100.0)
    assert abs(s["total_net_pnl"] - (-4.1375)) < 1e-12
    print("hand ledger next-open: gross -3, fees 0.615, funding -0.5225, net -4.1375")


def test_hand_ledger_other_timings():
    sc = rp.ledger(HAND_BARS, HAND_TARGET, interval="5m", execution="same-close")
    assert np.allclose(sc["gross_pnl"], [0, 1, 0, -6, 0], atol=1e-12)
    assert np.allclose(sc["traded_notional"], [0, 101, 0, 306, 210], atol=1e-12)
    so = rp.ledger(HAND_BARS, HAND_TARGET, interval="5m", execution="signal-open")
    assert np.allclose(so["gross_pnl"], [1, 1, 3, 0, 0], atol=1e-12)
    assert np.allclose(so["traded_notional"], [100, 0, 309, 204, 0], atol=1e-12)


def test_hand_ledger_inverse():
    bars = _bars([50000, 50500, 52000], [50500, 52000, 51000])
    led = rp.ledger(bars, [10, 10, 0], interval="5m", fee_bps=5, inverse=True, contract_value=100)
    exp_gross = [0, 1000 * (1 / 50500 - 1 / 52000), 1000 * (1 / 52000 - 1 / 51000)]
    exp_fee = [0, 1000 / 50500 * 5e-4, 0]
    assert np.allclose(led["gross_pnl"], exp_gross, rtol=0, atol=1e-12)
    assert np.allclose(led["fee"], exp_fee, rtol=0, atol=1e-12)
    assert abs(led["gross_pnl"].sum() - 1000 * (1 / 50500 - 1 / 51000)) < 1e-12


def test_flat_position_is_zero():
    led = rp.ledger(HAND_BARS, [0] * 5, interval="5m", fee_bps=10, half_spread_bps=3,
                    slippage_bps=2, funding=HAND_FUNDING)
    assert (led[["gross_pnl", "fee", "spread_cost", "slippage_cost", "funding", "net_pnl"]] == 0).all().all()


def _random_perp(n=2000, seed=7, phi=0.0, sigma=0.001, rate_mu=5e-5):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n) * sigma
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + e[i]
    c = 100.0 * np.exp(np.cumsum(r))
    o = np.concatenate([[100.0], c[:-1]])                       # continuous: open = previous close
    h, l = np.maximum(o, c) * (1 + 0.0002), np.minimum(o, c) * (1 - 0.0002)
    bars = _bars(o, c, h, l)
    bars["volume_notional"] = 5e8
    known = bars["time"] + pd.Timedelta("5min")
    on = (known.dt.hour % 8 == 0) & (known.dt.minute == 0)
    rates = rate_mu + rng.standard_normal(int(on.sum())) * 2e-5
    funding = pd.DataFrame({"settle_ts": known[on].reset_index(drop=True), "rate": rates,
                            "mark": c[on.to_numpy()] * (1 + 1e-4)})
    funding["settle_ts"] = pd.to_datetime(funding["settle_ts"], utc=True)
    return bars, funding


def test_constant_long_is_price_return_minus_funding():
    bars, funding = _random_perp()
    cap = 1000.0
    for sizing in ("fixed-notional", "compound"):
        led = rp.ledger(bars, np.ones(len(bars)), interval="5m", sizing=sizing, capital=cap, funding=funding)
        entry = bars["open"].iloc[1]
        q = cap / entry
        held = funding["settle_ts"] > bars["time"].iloc[1]
        paid = (q * funding.loc[held, "mark"] * funding.loc[held, "rate"]).sum()
        price_ret = bars["close"].iloc[-1] / entry - 1
        got = led["net_pnl"].sum() / cap
        exp = price_ret - paid / cap
        assert abs(got - exp) < 1e-12, (sizing, got, exp)
    print(f"constant 1x long: price return {price_ret:.6%}, funding paid {paid / cap:.6%} of capital")


def test_settlements_from_bars_uses_the_bar_that_ends_at_settlement():
    t = pd.date_range("2025-05-01 07:50", periods=4, freq="5min", tz="UTC")
    fb = pd.DataFrame({"time": t, "funding_rate": [1.0, 2.0, 3.0, 4.0]})
    s = rp.settlements_from_bars(fb, "5m", 8)
    assert len(s) == 1 and s["settle_ts"].iloc[0] == pd.Timestamp("2025-05-01 08:00", tz="UTC")
    assert s["rate"].iloc[0] == 2.0  # the bar labelled 07:55, not the one labelled 08:00


def test_break_even_cost_is_where_net_crosses_zero():
    bars, funding = _random_perp(phi=0.3, seed=3)
    target = np.sign(bars["close"].diff().fillna(0)).to_numpy()
    curve, info = cs.cost_curve(bars, target, interval="5m", costs_bps=[0, 1, 2],
                                sizing="units", capital=100.0, funding=funding)
    be = info["breakeven_cost_bps_per_side"]
    assert be > 0
    at_be, _ = cs.cost_curve(bars, target, interval="5m", costs_bps=[be], sizing="units",
                             capital=100.0, funding=funding)
    assert abs(at_be["net_pnl"].iloc[0]) < 1e-9
    slope = curve["net_pnl"].diff().dropna().to_numpy()
    assert np.allclose(slope, -info["traded_notional"] / 1e4, rtol=1e-9)
    print(f"toy momentum break-even {be:.4f} bp per side")


def test_liquidation_price_matches_isolated_margin_formula():
    F, L, mmr = 100.0, 10.0, 0.005
    bars = _bars([100, 100], [100, 100], h=[100, 100], l=[100, 100])
    led = rp.ledger(bars, [L, L], interval="5m", execution="signal-open", sizing="fixed-notional",
                    capital=1.0)  # weight 10 of capital 1: 10x
    r = lc.check(bars, led, 1.0, mmr)
    assert not r["liquidated"]
    p_liq = F * (1 - 1 / L) / (1 - mmr)
    bars2 = _bars([100, 100], [100, 100], h=[100, 100], l=[100, p_liq - 1e-9])
    led2 = rp.ledger(bars2, [L, L], interval="5m", execution="signal-open", sizing="fixed-notional", capital=1.0)
    r2 = lc.check(bars2, led2, 1.0, mmr)
    assert r2["liquidated"] and abs(r2["liquidation_price"] - p_liq) < 1e-9
    assert not r2["close_crossed"]


# ----------------------------------------------------------------------------- planted bugs
FEE = 1.0  # bp per fill


def _user_backtest(bars, target, funding, *, same_bar=False, funding_mode="ok", fees_on_pnl=False):
    """A vectorised backtest as people write it: hold yesterday's decision, mark close to close."""
    tgt = pd.Series(target, index=bars.index, dtype=float)
    held = tgt if same_bar else tgt.shift(1).fillna(0.0)
    px = bars["close"]
    gross = (held * px.diff()).fillna(0.0)
    traded = (held.diff().fillna(held)).abs() * px.shift(1).fillna(bars["open"])
    fee = FEE / 1e4 * (gross.abs() if fees_on_pnl else traded)
    known = bars["time"] + pd.Timedelta("5min")
    f = pd.Series(0.0, index=bars.index)
    m = known.isin(funding["settle_ts"])
    fr = funding.set_index("settle_ts")
    rate = known[m].map(fr["rate"]).to_numpy()
    mark = known[m].map(fr["mark"]).to_numpy()
    if funding_mode == "ok":
        f[m] = -held[m] * mark * rate
    elif funding_mode == "abs":          # the bug: every position pays
        f[m] = -held[m].abs() * mark * rate
    net = gross - fee + f
    return pd.DataFrame({"time": bars["time"], "pnl": net, "gross": gross, "fee": fee, "funding": f})


def _write(tmp_path, bars, target, funding, results, extra=()):
    b = bars.copy()
    b["target"] = target
    b.to_csv(tmp_path / "bars.csv", index=False)
    funding.to_csv(tmp_path / "funding.csv", index=False)
    results.to_csv(tmp_path / "results.csv", index=False)
    out = tmp_path / "audit.json"
    argv = ["--input", str(tmp_path / "bars.csv"), "--pos-col", "target", "--interval", "5m",
            "--sizing", "units", "--capital", "1000", "--fee-bps", str(FEE),
            "--funding", str(tmp_path / "funding.csv"), "--results", str(tmp_path / "results.csv"),
            "--json", str(out), *extra]
    assert ab.main(argv) == 0
    return json.loads(out.read_text())


def _status(a, n):
    return a["checks"][n - 1]["status"]


@pytest.fixture(scope="module")
def market():
    bars, funding = _random_perp(n=3000, phi=0.3, seed=11, rate_mu=8e-5)
    target = np.sign(bars["close"].diff().fillna(0)).to_numpy() * 2.0   # momentum, long and short
    return bars, funding, target


CLEAN_FLAGS = ["--trials", "1", "--lookahead-audited", "--oos-start", "2025-01-06", "--lot", "1",
               "--symbol", "AAA"]


def test_clean_control_has_no_fail(tmp_path, market):
    bars, funding, target = market
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding), CLEAN_FLAGS)
    assert a["fails"] == 0, [c for c in a["checks"] if c["status"] == "FAIL"]
    assert _status(a, 1) == "PASS" and _status(a, 4) == "PASS" and _status(a, 5) == "PASS"
    # with a universe file showing no delistings, every check passes
    pd.DataFrame({"symbol": ["AAA"], "listed": ["2024-01-01"], "delisted": [None]}).to_csv(
        tmp_path / "u.csv", index=False)
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding),
               CLEAN_FLAGS + ["--universe", str(tmp_path / "u.csv")])
    assert a["verdict"] == "valid as stated", [c for c in a["checks"] if c["status"] != "PASS"]
    print(f"clean control: {a['verdict']} ({len(a['checks'])} checks)")


def test_bug_same_bar_execution(tmp_path, market):
    bars, funding, target = market
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding, same_bar=True), CLEAN_FLAGS)
    assert _status(a, 1) == "FAIL" and "same-bar" in a["checks"][0]["evidence"]
    assert a["verdict"] == "invalid"
    tv = a["timing_variants"]
    print(f"same-bar: gross Sharpe as reported {tv['signal-open']['sharpe_gross']:.1f}, "
          f"next-open {tv['next-open']['sharpe_gross']:.1f}")


def test_bug_no_funding(tmp_path, market):
    bars, funding, target = market
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding, funding_mode="none"),
               CLEAN_FLAGS)
    assert _status(a, 5) == "FAIL" and "no funding" in a["checks"][4]["evidence"]
    # and when the backtest has no funding column at all, the audit still sees it from net PnL
    res = _user_backtest(bars, target, funding, funding_mode="none").drop(columns=["funding", "gross"])
    a2 = _write(tmp_path, bars, target, funding, res, CLEAN_FLAGS)
    assert _status(a2, 5) == "FAIL" and "WITHOUT funding" in a2["checks"][4]["evidence"]


def test_bug_wrong_funding_sign_for_shorts(tmp_path, market):
    bars, funding, target = market
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding, funding_mode="abs"),
               CLEAN_FLAGS)
    assert _status(a, 5) == "FAIL" and "shorts" in a["checks"][4]["evidence"]


def test_bug_fees_on_pnl(tmp_path, market):
    bars, funding, target = market
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding, fees_on_pnl=True),
               CLEAN_FLAGS)
    assert _status(a, 4) == "FAIL" and "on PnL" in a["checks"][3]["evidence"]


def test_bug_liquidation_the_close_never_saw(tmp_path):
    n = 300
    c = np.full(n, 100.0)
    o = c.copy()
    h, l = c + 0.1, c - 0.1
    l[150] = 88.0                      # a wick: 12% down and back; close stays at 100
    bars = _bars(o, c, h, l)
    bars["volume_notional"] = 1e9
    target = np.full(n, 10.0)          # 10 units of a 100 price on 100 of capital: 10x long
    funding = pd.DataFrame({"settle_ts": pd.to_datetime([], utc=True), "rate": [], "mark": []})
    res = _user_backtest(bars, target, funding)
    a = _write(tmp_path, bars, target, funding, res,
               ["--capital", "100", "--mmr", "0.005", *CLEAN_FLAGS])
    assert _status(a, 6) == "FAIL" and "never crossed" in a["checks"][5]["evidence"]
    # SKILL.md's 90.46: 10 units from 100 on 100 of capital, less the 1 bp entry fee, mmr 0.005
    assert a["liquidation"]["liquidation_price"] == pytest.approx((1000 - (100 - 1000 * FEE / 1e4)) / (10 * 0.995))
    assert round(a["liquidation"]["liquidation_price"], 2) == 90.46 and round(100 * 0.9 / 0.995, 2) == 90.45
    print(f"liquidation at {a['liquidation']['max_leverage']:.0f}x:", a["checks"][5]["evidence"])


def test_bug_survivorship(tmp_path, market):
    bars, funding, target = market
    syms = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    pd.DataFrame({"symbol": syms, "listed": ["2024-01-01"] * 5,
                  "delisted": [None, None, None, "2025-01-03", "2025-01-08"]}).to_csv(tmp_path / "u.csv", index=False)
    pos = pd.concat([pd.DataFrame({"time": bars["time"], "symbol": s, "target": target}) for s in syms[:3]])
    pos.to_csv(tmp_path / "pos.csv", index=False)
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding),
               ["--positions", str(tmp_path / "pos.csv"), "--universe", str(tmp_path / "u.csv"),
                *CLEAN_FLAGS])
    assert _status(a, 3) == "FAIL" and "survivorship" in a["checks"][2]["evidence"]


def test_six_of_six_and_wrong_annualisation(tmp_path, market):
    """Summary line for the README; plus the 252-day Sharpe on 5m bars is caught."""
    bars, funding, target = market
    res = _user_backtest(bars, target, funding)
    r = res["pnl"] / 1000.0
    wrong = float(r.mean() / r.std() * math.sqrt(252))
    a = _write(tmp_path, bars, target, funding, res, CLEAN_FLAGS + ["--user-sharpe", str(wrong)])
    assert _status(a, 9) == "FAIL" and "252" in a["checks"][8]["evidence"]
    print("planted bugs flagged: 6/6 (see the six test_bug_* tests)")


# ----------------------------------------------------------------------------- network
@pytest.mark.network
def test_constant_long_on_aperiodic_btc_with_binance_settled_funding():
    import qsio
    bars = qsio.fetch_aperiodic("ohlcv", sample="btc-5m")
    fr = pd.read_csv(FIXTURES / "backtest-audit" / "BTCUSDT-fundingRate-2025-05.csv")
    settle = pd.to_datetime(fr["calc_time"], unit="ms", utc=True).dt.round("1s")
    dp = qsio.fetch_aperiodic("derivative_price", sample="btc-5m")
    mark_at = dict(zip(dp["time"] + pd.Timedelta("5min"), dp["mark_price"]))
    funding = pd.DataFrame({"settle_ts": settle, "rate": fr["last_funding_rate"].astype(float),
                            "mark": settle.map(mark_at)})
    funding = funding[funding["mark"].notna()]
    cap = 100_000.0
    led = rp.ledger(bars, np.ones(len(bars)), interval="5m", sizing="fixed-notional", capital=cap,
                    funding=funding)
    entry = bars["open"].iloc[1]
    q = cap / entry
    held = funding["settle_ts"] > bars["time"].iloc[1]
    paid = float((q * funding.loc[held, "mark"] * funding.loc[held, "rate"]).sum() / cap)
    price_ret = float(bars["close"].iloc[-1] / entry - 1)
    got = float(led["net_pnl"].sum() / cap)
    assert abs(got - (price_ret - paid)) < 1e-9
    print("identity holds to 1e-9")
    print(f"BTC May 2025, 1x long from {bars['time'].iloc[1]}: price return {price_ret:.4%}, "
          f"funding paid {paid:.4%} at {int(held.sum())} settlements, total {got:.4%}")


@pytest.mark.network
def test_demo_worked_example(capsys):
    """The numbers quoted in SKILL.md's worked example."""
    bars, target, funding, user, prov = ab.demo_inputs()
    args = ab.build_parser().parse_args(["--demo"])
    args.costs = [0.0, 5.0]
    args.interval, args.sizing, args.capital, args.fee_bps = "5m", "compound", 100_000.0, 5.0
    args.spread_col, args.mmr, args.symbol = "spread_bps_avg", 0.0, "BTCUSDT"
    hs = bars["spread_bps_avg"].to_numpy(float) / 2
    a = ab.audit(args, bars, target, funding, hs, prov, user)
    s, tv, cc = a["recomputed"], a["timing_variants"], a["cost_curve"]
    st = {c["n"]: c["status"] for c in a["checks"]}
    assert a["verdict"] == "invalid" and st[1] == st[4] == st[5] == "FAIL"
    assert tv["signal-open"]["sharpe_gross"] > 100 > 0 > tv["next-open"]["sharpe_gross"]
    assert s["fills"] == 4098 and a["breakeven"]["breakeven_cost_bps_per_side"] < 0
    # the quoted Sharpes are the strategy's own: what the naive backtest prints, and next-open
    # fills at fixed notional (gross Sharpe does not depend on the costs that shrink the account)
    assert round(tv["signal-open"]["sharpe_gross"], 1) == 131.2 and round(tv["next-open"]["sharpe_gross"], 2) == -2.63
    u = user["net"] / (100_000 + user["net"].cumsum().shift(1).fillna(0.0))
    assert rp.sharpe(u, "5m") == pytest.approx(tv["signal-open"]["sharpe_gross"], abs=0.01)
    fixed = rp.summarize(rp.ledger(bars, target, interval="5m", sizing="fixed-notional", capital=1e5), 1e5)
    assert fixed["sharpe_gross"] == pytest.approx(tv["next-open"]["sharpe_gross"], abs=0.01)
    # under compounding c* is where the compounded total return is zero (-0.154 bp per side)
    be = a["breakeven"]["breakeven_cost_bps_per_side"]
    at_be = rp.ledger(bars, target, interval="5m", sizing="compound", capital=1e5, fee_bps=be, funding=funding)
    assert abs(at_be["net_pnl"].sum()) < 1e-6 and round(be, 2) == -0.15
    with capsys.disabled():
        print(f"\nDEMO naive same-bar gross Sharpe {tv['signal-open']['sharpe_gross']:.1f}; "
              f"next-open gross Sharpe {tv['next-open']['sharpe_gross']:.2f}; "
              f"zero-cost total return {cc[0]['total_return']:.2%} (Sharpe {cc[0]['sharpe_net']:.2f}); "
              f"net at 5 bp + half spread + funding {s['total_return_net']:.2%} (Sharpe {s['sharpe_net']:.2f}); "
              f"fills {s['fills']}; settlements held {s['settlements_held']}; funding {s['total_funding']:.2f} "
              f"on 100,000; fees {s['total_fee']:.2f}; spread {s['total_spread_cost']:.2f}; "
              f"break-even {a['breakeven']['breakeven_cost_bps_per_side']:.2f} bp per side; "
              f"one more bar of delay {a['delayed_one_bar_sharpe_gross']:.2f}")


# ----------------------------------------------------------------------------- regressions
def test_funding_on_weekly_bars_and_several_settlements_per_bar():
    """Settlements are matched by search, not by rounding to an epoch grid: weekly bars that start
    on a Monday used to raise 'settlement in a gap'. Each settlement pays at its own mark."""
    wk = _bars([100, 110, 120], [110, 120, 130], start=pd.Timestamp("2025-01-06", tz="UTC"), freq="7D")
    f = pd.DataFrame({"settle_ts": pd.to_datetime(["2025-01-14 08:00", "2025-01-20 00:00"], utc=True),
                      "rate": [0.001, 0.002]})
    led = rp.ledger(wk, [1, 1, 1], interval="1w", funding=f)
    # bar 1 (Jan 13-20) holds 1 unit through both; no mark given, so its close (120) is the price
    assert np.allclose(led["funding"], [0, -1 * 120 * (0.001 + 0.002), 0], atol=1e-12)
    day = _bars([100, 100], [100, 100], freq="1D")
    f3 = pd.DataFrame({"settle_ts": day["time"].iloc[1] + pd.to_timedelta(["8h", "16h", "24h"]),
                       "rate": [0.001, 0.002, 0.003], "mark": [90.0, 100.0, 110.0]})
    led = rp.ledger(day, [-2, -2], interval="1d", funding=f3)
    assert abs(led["funding"].iloc[1] - 2 * (90 * 0.001 + 100 * 0.002 + 110 * 0.003)) < 1e-12
    assert led.attrs["n_settlements"] == 3


def test_compound_sizing_stops_when_the_account_is_gone():
    """Compounding on negative equity used to open the OPPOSITE position (weight x negative equity)."""
    bars = _bars([100] * 6, [100] * 6)
    target = [1, -1, 1, -1, 1, -1]
    led = rp.ledger(bars, target, interval="5m", sizing="compound", capital=100.0, fee_bps=6000)
    q = led["position"].to_numpy()
    eff = np.concatenate([[0], target[:-1]])
    assert (q * eff >= 0).all(), q            # never against the target
    assert (q[3:] == 0).all()                 # 60% per side: gone after the first flip


def test_drawdown_counts_from_the_starting_capital():
    """A loss in the first bar is a drawdown from the capital, not from the first bar's equity."""
    bars = _bars([100, 95, 95], [90, 95, 95])
    led = rp.ledger(bars, [1, 1, 1], interval="5m", execution="signal-open", sizing="fixed-notional",
                    capital=100.0)
    assert abs(rp.summarize(led, 100.0)["max_drawdown_net"] - (-0.10)) < 1e-12


def test_short_liquidation_uses_the_bar_high():
    L, mmr = 10.0, 0.005
    p_liq = 100.0 * (1 + 1 / L) / (1 + mmr)  # isolated short: entry x (1 + 1/L) / (1 + mmr)
    for hi, hit in ((p_liq - 1e-9, False), (p_liq + 1e-9, True)):
        bars = _bars([100, 100], [100, 100], h=[100, hi], l=[100, 100])
        led = rp.ledger(bars, [-L, -L], interval="5m", execution="signal-open", sizing="fixed-notional",
                        capital=1.0)
        r = lc.check(bars, led, 1.0, mmr)
        assert r["liquidated"] is hit
        if hit:
            assert abs(r["liquidation_price"] - p_liq) < 1e-9 and not r["close_crossed"]


def test_zero_rate_settlements_are_not_missing_funding(tmp_path, market):
    bars, funding, target = market
    zero = funding.assign(rate=0.0)
    a = _write(tmp_path, bars, target, zero, _user_backtest(bars, target, zero), CLEAN_FLAGS)
    assert _status(a, 5) == "PASS", a["checks"][4]


def test_epoch_millisecond_times_are_read_as_milliseconds(tmp_path):
    """pandas reads integer times as nanoseconds: epoch-ms bars landed in 1970 and every funding
    settlement silently fell outside them."""
    bars, funding = _random_perp(n=400)
    ms = lambda t: (t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")
    bars.assign(time=ms(bars["time"]), target=1.0).to_csv(tmp_path / "b.csv", index=False)
    funding.assign(settle_ts=ms(funding["settle_ts"])).to_csv(tmp_path / "f.csv", index=False)
    rp.main(["--input", str(tmp_path / "b.csv"), "--pos-col", "target", "--interval", "5m",
             "--funding", str(tmp_path / "f.csv"), "--ledger", str(tmp_path / "l.csv"),
             "--json", str(tmp_path / "s.json")])
    s = json.loads((tmp_path / "s.json").read_text())
    assert s["settlements"] == s["settlements_held"] == len(funding) == 4
    assert pd.read_csv(tmp_path / "l.csv")["time"].iloc[0].startswith("2025-01-01 00:00:00")


@pytest.mark.parametrize("break_it, message", [
    (lambda d: d["bars"].drop(columns="close"), "close"),
    (lambda d: d["bars"].assign(close=[np.nan] + [101.0] * 3), "missing open/high/low/close"),
    (lambda d: d["funding"].rename(columns={"settle_ts": "settle_time_utc", "rate": "funding_rate"}),
     "settle_ts"),
    (lambda d: d["positions"].assign(time=d["positions"]["time"] + pd.Timedelta("1min")),
     "no time matches"),
])
def test_bad_inputs_fail_with_a_message(tmp_path, break_it, message):
    bars = _bars([100, 101, 102, 103], [101, 102, 103, 104])
    d = dict(bars=bars, funding=HAND_FUNDING.copy(),
             positions=pd.DataFrame({"time": bars["time"], "target": [1, 1, 0, 0]}))
    which = "bars" if message in ("close", "missing open/high/low/close") else \
        "funding" if message == "settle_ts" else "positions"
    d[which] = break_it(d)
    for k, v in d.items():
        v.to_csv(tmp_path / f"{k}.csv", index=False)
    with pytest.raises(SystemExit) as e:
        rp.main(["--input", str(tmp_path / "bars.csv"), "--positions", str(tmp_path / "positions.csv"),
                 "--pos-col", "target", "--interval", "5m", "--funding", str(tmp_path / "funding.csv")])
    assert message in str(e.value), e.value


def test_settlement_in_a_gap_fails_with_a_message(tmp_path):
    bars = _bars([100] * 6, [100] * 6).drop(index=[3]).assign(target=1.0)   # the 00:15 bar is missing
    bars.to_csv(tmp_path / "b.csv", index=False)
    pd.DataFrame({"settle_ts": [T0 + pd.Timedelta("20min")], "rate": [1e-4]}).to_csv(tmp_path / "f.csv", index=False)
    argv = ["--input", str(tmp_path / "b.csv"), "--pos-col", "target", "--interval", "5m",
            "--funding", str(tmp_path / "f.csv")]
    for main in (rp.main, cs.main, ab.main):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert "gap" in str(e.value)


# ----------------------------------------------------------------------------- regressions (review 2)
def test_compound_gross_sharpe_does_not_depend_on_costs():
    """Under compounding, gross PnL was divided by a gross-only equity path: as fees ate the
    account the late returns shrank and the gross Sharpe moved with the fee (demo: -1.97 at 5 bp
    instead of -2.63). It is now gross PnL over the net equity that sized the position."""
    bars, funding = _random_perp(n=4000, phi=0.2, seed=5)
    target = (bars["close"].diff().fillna(0) > 0).astype(float).to_numpy()
    s = {fee: rp.summarize(rp.ledger(bars, target, interval="5m", sizing="compound", capital=1e5,
                                     fee_bps=fee), 1e5)["sharpe_gross"] for fee in (0.0, 5.0, 20.0)}
    fixed = rp.summarize(rp.ledger(bars, target, interval="5m", sizing="fixed-notional", capital=1e5),
                         1e5)["sharpe_gross"]
    print(f"\ncompound gross Sharpe at 0, 5, 20 bp: {s[0.0]:.3f}, {s[5.0]:.3f}, {s[20.0]:.3f}; "
          f"fixed notional {fixed:.3f}")
    assert abs(s[5.0] / s[0.0] - 1) < 0.01 and abs(s[20.0] / s[0.0] - 1) < 0.02
    assert abs(s[0.0] / fixed - 1) < 0.02


def test_compound_break_even_is_where_compounded_return_is_zero():
    """(gross + funding) / turnover is exact only when sizes do not follow the equity. On a
    compounding toy it said 1.29 bp, where the return is still +15%; the root is 1.37 bp."""
    rng = np.random.default_rng(3)
    n, phi = 20000, 0.15
    e, r = rng.normal(0, 1e-3, n), np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + e[i]
    c = 100 * np.exp(np.cumsum(r))
    o = np.concatenate([[100.0], c[:-1]])
    bars = _bars(o, c, np.maximum(o, c), np.minimum(o, c))
    target = np.sign(np.concatenate([[0], np.diff(c)]))
    curve, info = cs.cost_curve(bars, target, interval="5m", costs_bps=[0.0], sizing="compound", capital=1e5)
    be = info["breakeven_cost_bps_per_side"]
    linear = (info["gross_pnl"] + info["funding"]) / info["traded_notional"] * 1e4
    at = lambda x: cs.cost_curve(bars, target, interval="5m", costs_bps=[x], sizing="compound",
                                 capital=1e5)[0]["total_return"].iloc[0]
    print(f"\ncompound toy: first estimate {linear:.3f} bp (return there {at(linear):+.2%}), "
          f"break-even {be:.3f} bp (return there {at(be):+.1e})")
    assert abs(at(be)) < 1e-9 and at(linear) > 0.1 and be > linear + 0.05
    # fixed notional keeps the exact linear formula
    _, fi = cs.cost_curve(bars, target, interval="5m", costs_bps=[0.0], sizing="fixed-notional", capital=1e5)
    assert fi["breakeven_cost_bps_per_side"] == pytest.approx(
        (fi["gross_pnl"] + fi["funding"]) / fi["traded_notional"] * 1e4, abs=1e-12)


def test_funding_for_a_position_not_held_through_the_settlement_fails(tmp_path, market):
    """A short opened at the close of the bar that ends at a settlement (left-labelled bars) and
    covered a bar later holds no settlement; a backtest that books the funding anyway used to
    PASS check 5 ('no position is held at any settlement'). The funding-snipe eval's trap."""
    bars, funding, _ = market
    known = bars["time"] + pd.Timedelta("5min")
    at_s = known.isin(funding["settle_ts"]).to_numpy()
    target = np.where(at_s, -1.0, 0.0)                 # decided at the close that IS the settlement
    res = pd.DataFrame({"time": bars["time"], "gross": 0.0, "fee": 0.0, "funding": 0.0})
    rate = known.map(funding.set_index("settle_ts")["rate"])
    for i in np.flatnonzero(at_s[:-1]):
        res.loc[i + 1, "gross"] = -(bars["close"].iloc[i + 1] - bars["close"].iloc[i])
        res.loc[i + 1, "funding"] = bars["close"].iloc[i] * rate.iloc[i]     # "received"
        res.loc[[i, i + 1], "fee"] = FEE / 1e4 * bars["close"].iloc[i]
    res["pnl"] = res["gross"] - res["fee"] + res["funding"]
    a = _write(tmp_path, bars, target, funding, res, CLEAN_FLAGS + ["--same-bar"])
    assert _status(a, 5) == "FAIL" and "no position was held through" in a["checks"][4]["evidence"]
    assert a["recomputed"]["settlements_held"] == 0
    print("phantom funding:", a["checks"][4]["evidence"][:120])


def test_funding_booked_one_bar_late_is_not_missing(tmp_path, market):
    """The right amounts booked on the bar stamped AT the settlement used to FAIL as 'books no
    funding'. They are the same money, a bar later."""
    bars, funding, target = market
    res = _user_backtest(bars, target, funding)
    res["funding"] = res["funding"].shift(1).fillna(0.0)
    res["pnl"] = res["gross"] - res["fee"] + res["funding"]
    a = _write(tmp_path, bars, target, funding, res, CLEAN_FLAGS)
    assert _status(a, 5) == "PASS" and "booked one bar late" in a["checks"][4]["evidence"]


def test_funding_accrued_every_bar_is_a_warning(tmp_path, market):
    bars, funding, target = market
    res = _user_backtest(bars, target, funding)
    held = pd.Series(target, dtype=float).shift(1).fillna(0.0)
    res["funding"] = -held * bars["close"] * 8e-5 / 96          # rate / 96 bars, every bar
    res["pnl"] = res["gross"] - res["fee"] + res["funding"]
    a = _write(tmp_path, bars, target, funding, res, CLEAN_FLAGS)
    assert _status(a, 5) == "WARN" and "between settlements" in a["checks"][4]["evidence"]


def test_sharpe_annualised_with_252_times_bars_a_day_fails(tmp_path, market):
    """sqrt(252 * 288) on 5m crypto bars (the review-fees-funding eval) implies 72,576 periods a
    year; it was a WARN ('some other number')."""
    bars, funding, target = market
    res = _user_backtest(bars, target, funding)
    r = res["pnl"] / 1000.0
    a = _write(tmp_path, bars, target, funding, res,
               CLEAN_FLAGS + ["--user-sharpe", str(float(r.mean() / r.std() * math.sqrt(252 * 288)))])
    assert _status(a, 9) == "FAIL" and "252 x 288 = 72,576" in a["checks"][8]["evidence"]


def test_liquidation_on_mark_extremes(tmp_path):
    """Venues liquidate on the mark price. A traded wick the mark did not follow is flagged on
    traded extremes (conservative) and not on the mark's."""
    bars = _bars([100] * 4, [100] * 4, h=[100.1] * 4, l=[100, 100, 88.0, 100])
    bars["mark_high"], bars["mark_low"] = 100.05, [100, 100, 97.0, 100]
    led = rp.ledger(bars, [10.0] * 4, interval="5m", sizing="units", capital=100.0)
    assert lc.check(bars, led, 100.0, 0.005)["liquidated"]
    r = lc.check(bars, led, 100.0, 0.005, "mark_high", "mark_low")
    assert not r["liquidated"] and r["extremes"] == "mark"
    bars["target"] = 10.0
    bars.to_csv(tmp_path / "b.csv", index=False)
    argv = ["--input", str(tmp_path / "b.csv"), "--pos-col", "target", "--interval", "5m",
            "--capital", "100", "--mmr", "0.005"]
    assert lc.main(argv) == 0
    with pytest.raises(SystemExit, match="no column 'nope'"):
        lc.main(argv + ["--mark-low-col", "nope"])


def test_positions_file_with_only_changes_is_noted(tmp_path, capsys):
    bars = _bars([100] * 10, [100] * 10)
    bars.to_csv(tmp_path / "b.csv", index=False)
    pd.DataFrame({"time": bars["time"].iloc[[2, 6]], "target": [1.0, 0.0]}).to_csv(tmp_path / "p.csv", index=False)
    rp.main(["--input", str(tmp_path / "b.csv"), "--positions", str(tmp_path / "p.csv"),
             "--pos-col", "target", "--interval", "5m"])
    assert "8 of 10 bars have no row" in capsys.readouterr().err


def test_dead_symbols_in_the_positions_but_never_held_are_not_survivorship(tmp_path, market):
    bars, funding, target = market
    syms = ["AAA", "BBB", "DDD"]
    pd.DataFrame({"symbol": syms, "listed": ["2024-01-01"] * 3,
                  "delisted": [None, None, "2025-01-03"]}).to_csv(tmp_path / "u.csv", index=False)
    pos = pd.concat([pd.DataFrame({"time": bars["time"], "symbol": s,
                                   "target": target if s != "DDD" else 0.0}) for s in syms])
    pos.to_csv(tmp_path / "pos.csv", index=False)
    a = _write(tmp_path, bars, target, funding, _user_backtest(bars, target, funding),
               ["--positions", str(tmp_path / "pos.csv"), "--universe", str(tmp_path / "u.csv"),
                *CLEAN_FLAGS])
    assert _status(a, 3) == "PASS", a["checks"][2]


@pytest.mark.network
def test_running_estimate_settlements_are_close_to_the_settled_rates():
    """--funding-bars (and the demo) take the last running estimate before each settlement. On BTC
    May 2025 it is within 2e-6 of Binance's settled rate, but not equal: prefer the venue's
    settled history when you have it (--funding)."""
    import qsio
    fund = qsio.fetch_aperiodic("funding", sample="btc-5m")
    est = rp.settlements_from_bars(fund, "5m", 8)
    fr = pd.read_csv(FIXTURES / "backtest-audit" / "BTCUSDT-fundingRate-2025-05.csv")
    settled = pd.Series(fr["last_funding_rate"].astype(float).to_numpy(),
                        index=pd.to_datetime(fr["calc_time"], unit="ms", utc=True).dt.round("1s"))
    m = est.set_index("settle_ts")["rate"].to_frame("est").join(settled.rename("settled"), how="inner")
    d = (m["est"] - m["settled"]).abs()
    print(f"running estimate vs settled, {len(m)} settlements: {int((d > 1e-12).sum())} differ, "
          f"max |diff| {d.max():.2e}, median relative {float((d / m['settled'].abs()).median()):.2%}")
    assert len(m) == 92 and 0 < d.max() < 2e-6 and (d > 1e-12).sum() > 80


def test_monthly_bars_end_at_the_next_month_not_after_30_44_days():
    """A 1mo bar opened on Mar 1 holds settlements up to Apr 1 00:00. A fixed step of 30.44 days
    ended February's bar on Mar 3 10:29 (taking March's Mar 2 settlement) and March's on Mar 31
    10:29 (dropping the Mar 31 16:00 one)."""
    mo = _bars([100, 110, 120], [110, 120, 130], start=pd.Timestamp("2025-01-01", tz="UTC"), freq="MS")
    f = pd.DataFrame({"settle_ts": pd.to_datetime(["2025-03-01 00:00", "2025-03-02 08:00",
                                                   "2025-03-31 16:00"], utc=True),
                      "rate": [0.001, 0.002, 0.004]})
    led = rp.ledger(mo, [1, 1, 1], interval="1mo", funding=f)
    # held from February (next-open fills); Feb's bar (close 120) pays Mar 1, March's (130) the rest
    assert np.allclose(led["funding"], [0, -120 * 0.001, -130 * (0.002 + 0.004)], atol=1e-12)
    assert led.attrs["n_settlements"] == 3
    from types import SimpleNamespace
    _, ev = ab.c12_data(SimpleNamespace(interval="1mo"), mo)
    assert "0 gaps" in ev, ev   # 31-day months are not gaps
