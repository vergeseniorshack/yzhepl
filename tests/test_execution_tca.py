"""Known answers for execution-tca (scripts/tca.py).

Offline: a hand-computed buy; the decomposition sums to Perold's total to 1e-12 on random orders
(and at-fill + drift = execution); a mirrored sell costs exactly what the buy costs; notional
weighting vs the simple mean on a planted pair; as-of joins never use a later quote or an
unfinished bar; one-bar interval VWAP from real Binance aggTrades equals the kline's
quote_volume / volume; the square-root law by hand and its exponent recovered from simulated
orders; the mixed buy/sell worked example used by the eval.
Network: the free-sample demo runs, and one-bar VWAP equals Aperiodic `vwap`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tca

T0 = pd.Timestamp("2025-05-12 14:00", tz="UTC")
FIX = Path(__file__).parent / "fixtures" / "execution-tca"


def _quotes(times_mids, half_spread=0.1):
    return pd.DataFrame({"ts": [t for t, _ in times_mids],
                         "bid_px": [m - half_spread for _, m in times_mids],
                         "ask_px": [m + half_spread for _, m in times_mids]})


def _orders(rows):
    return pd.DataFrame(rows, columns=["order_id", "side", "target_qty", "decision_ts",
                                       "arrival_ts", "end_ts"])


def _fills(rows):
    return pd.DataFrame(rows, columns=["ts", "order_id", "qty", "price", "fee"])


def _run(orders, fills, quotes):
    o = orders.copy()
    o["side"] = tca.side_sign(o["side"])
    return tca.shortfall(o, fills, tca.Market(quotes=quotes))


def test_hand_computed_buy():
    q = _quotes([(T0, 100.0), (T0 + pd.Timedelta("1min"), 101.0), (T0 + pd.Timedelta("5min"), 102.0),
                 (T0 + pd.Timedelta("10min"), 103.0)])
    o = _orders([("A", "buy", 10, T0, T0 + pd.Timedelta("1min"), T0 + pd.Timedelta("10min"))])
    f = _fills([(T0 + pd.Timedelta("5min1s"), "A", 6, 102.5, 1.0)])
    r = _run(o, f, q).iloc[0]
    # paper: 10 @ 100 = 1000. delay 10*(101-100) = 10; execution 6*(102.5-101) = 9;
    # at fill 6*(102.5-102) = 3, drift 6*(102-101) = 6; opportunity 4*(103-101) = 8; fees 1
    assert (r.delay, r.execution, r.at_fill, r.drift, r.opportunity, r.fees) == (10, 9, 3, 6, 8, 1)
    assert r.total == 28 and r.total_bps == pytest.approx(280.0)
    print("hand-computed buy: IS 28 on 1000 = 280 bps (delay 10, execution 9, opportunity 8, fees 1)")


def test_components_sum_to_perold_total_on_random_orders():
    rng = np.random.default_rng(11)
    n = 400
    times = [T0 + pd.Timedelta(seconds=10 * i) for i in range(4000)]
    mids = 50000 * np.exp(np.cumsum(rng.normal(0, 2e-4, len(times))))
    q = _quotes(list(zip(times, mids)), half_spread=0.5)
    orders, fills = [], []
    for k in range(n):
        a = int(rng.integers(5, 3000))
        side = "buy" if rng.random() < 0.5 else "sell"
        X = float(rng.uniform(0.1, 20))
        end = a + int(rng.integers(5, 300))
        orders.append((f"o{k}", side, X, times[a - int(rng.integers(0, 5))], times[a], times[min(end, 3999)]))
        nf = int(rng.integers(0, 6))
        left = X * rng.uniform(0.3, 1.0)
        for j in range(nf):
            i = int(rng.integers(a, min(end, 3999) + 1))
            s = 1 if side == "buy" else -1
            fills.append((times[i], f"o{k}", left / nf, mids[i] + s * rng.uniform(-1, 4),
                          rng.normal(0.5, 1.0)))  # some negative fees: rebates
    O, F = _orders(orders), _fills(fills)
    per = _run(O, F, q)
    s = np.where(per.side == "buy", 1.0, -1.0)
    px_q = F.assign(v=F.qty * F.price).groupby("order_id").v.sum().reindex(per.order_id).fillna(0).to_numpy()
    perold = (s * (px_q + (per.target_qty - per.filled_qty) * per.end_mid - per.target_qty * per.decision_mid)
              + per.fees)
    parts = per.delay + per.execution + per.opportunity + per.fees
    err = float((np.abs(parts - perold) / per.paper_notional).max())
    err_exec = float((np.abs(per.at_fill + per.drift - per.execution) / per.paper_notional).max())
    err_bps = float(np.abs(per[["delay_bps", "execution_bps", "opportunity_bps", "fees_bps"]].sum(axis=1)
                           - per.total_bps).max())
    assert err < 1e-12 and err_exec < 1e-12 and err_bps < 1e-9
    print(f"{n} random orders: max |components - Perold total| / notional = {err:.1e}; "
          f"at-fill + drift vs execution {err_exec:.1e}")


def test_mirrored_sell_costs_the_same_as_the_buy():
    P0 = 100.0
    path = [(T0, 100.0), (T0 + pd.Timedelta("1min"), 100.4), (T0 + pd.Timedelta("3min"), 100.9),
            (T0 + pd.Timedelta("6min"), 101.3)]
    mirror = [(t, 2 * P0 - m) for t, m in path]
    o_b = _orders([("B", "buy", 5, T0, T0 + pd.Timedelta("1min"), T0 + pd.Timedelta("6min"))])
    o_s = _orders([("S", "sell", 5, T0, T0 + pd.Timedelta("1min"), T0 + pd.Timedelta("6min"))])
    f_b = _fills([(T0 + pd.Timedelta("3min"), "B", 3, 101.05, 0.2)])
    f_s = _fills([(T0 + pd.Timedelta("3min"), "S", 3, 2 * P0 - 101.05, 0.2)])
    b = _run(o_b, f_b, _quotes(path)).iloc[0]
    s = _run(o_s, f_s, _quotes(mirror)).iloc[0]
    for k in ("delay", "execution", "opportunity", "fees", "total"):
        assert b[k] == pytest.approx(s[k], abs=1e-9)
    assert b.total > 0 and s.total > 0
    # the classic error: (price - arrival) / arrival without the side flips the sell's sign
    naive_sell = (s.avg_px - s.arrival_mid) / s.arrival_mid * 1e4
    assert naive_sell < 0 < s.vs_arrival_bps
    print(f"mirror: buy IS {b.total:.6f} = sell IS {s.total:.6f}; unsigned sell slippage "
          f"{naive_sell:.2f} bps vs signed {s.vs_arrival_bps:.2f} bps")


def test_notional_weighted_vs_simple_mean_planted():
    q = _quotes([(T0, 100.0), (T0 + pd.Timedelta("1h"), 100.0)], half_spread=0.0)
    o = _orders([("big", "buy", 100, T0, T0, T0 + pd.Timedelta("10min")),
                 ("small", "buy", 1, T0, T0, T0 + pd.Timedelta("10min"))])
    f = _fills([(T0 + pd.Timedelta("1min"), "big", 100, 100.02, 0.0),     # 2 bps on 10,000
                (T0 + pd.Timedelta("1min"), "small", 1, 100.50, 0.0)])    # 50 bps on 100
    agg = tca.aggregate(_run(o, f, q))
    w = agg["notional_weighted_bps"]["total"]
    assert w == pytest.approx((2.0 + 0.5) / 10100 * 1e4)                   # 2.475 bps
    assert agg["simple_mean_total_bps"] == pytest.approx(26.0)
    print(f"planted pair: notional-weighted {w:.3f} bps vs simple mean "
          f"{agg['simple_mean_total_bps']:.1f} bps")


def test_asof_join_never_uses_a_later_quote_or_an_unfinished_bar():
    q = _quotes([(T0, 100.0), (T0 + pd.Timedelta("1min"), 105.0)])
    m = tca.Market(quotes=q)
    assert m.mid_at([T0 + pd.Timedelta("59s")])[0] == pytest.approx(100.0)
    assert m.mid_at([T0 + pd.Timedelta("1min")])[0] == pytest.approx(105.0)
    bars = pd.DataFrame({"time": pd.date_range(T0, periods=3, freq="5min"), "midprice": [1.0, 2.0, 3.0]})
    mb = tca.Market(bars=bars, interval="5m")
    # 14:07 sits inside the 14:05 bar, which closes at 14:10: only the 14:00 bar (known 14:05) counts
    assert mb.mid_at([T0 + pd.Timedelta("7min")])[0] == 1.0
    assert mb.mid_at([T0 + pd.Timedelta("10min")])[0] == 2.0


def test_fill_mid_is_the_quote_strictly_before_the_fill():
    """A quote stamped with the fill's own time can already show the fill (the ask it lifted is
    gone). The at-fill cost uses the prevailing mid, strictly before; arrival uses at-or-before."""
    q = _quotes([(T0, 100.0), (T0 + pd.Timedelta("2min"), 100.0), (T0 + pd.Timedelta("2min"), 100.5)])
    o = _orders([("A", "buy", 1, T0, T0, T0 + pd.Timedelta("5min"))])
    f = _fills([(T0 + pd.Timedelta("2min"), "A", 1, 100.1, 0.0)])
    r = _run(o, f, q).iloc[0]
    assert r.at_fill == pytest.approx(0.1) and r.drift == pytest.approx(0.0)   # not -0.4 and +0.5
    assert r.execution == pytest.approx(0.1)
    assert tca.Market(quotes=q).mid_at([T0 + pd.Timedelta("2min")])[0] == pytest.approx(100.5)


def test_market_rejects_unsorted_quotes_and_drops_bad_ones(capsys):
    q = _quotes([(T0 + pd.Timedelta("1min"), 101.0), (T0, 100.0)])
    with pytest.raises(SystemExit, match="not sorted"):
        tca.Market(quotes=q)
    q = _quotes([(T0, 100.0), (T0 + pd.Timedelta("1min"), 101.0), (T0 + pd.Timedelta("2min"), 102.0)])
    q.loc[1, "ask_px"] = np.nan                     # one-sided book: no mid, keep the last good one
    q.loc[2, "bid_px"] = 103.0                      # crossed
    m = tca.Market(quotes=q)
    assert m.mid_at([T0 + pd.Timedelta("3min")])[0] == pytest.approx(100.0)
    assert "dropped 2 quotes" in capsys.readouterr().err


def test_order_checks_end_ts_orphans_and_float_epochs(capsys):
    q = _quotes([(T0, 100.0)])
    o = _orders([("A", "buy", 1, T0, T0, T0 + pd.Timedelta("1min"))])
    late = _fills([(T0 + pd.Timedelta("2min"), "A", 1, 100.1, 0.0)])
    with pytest.raises(SystemExit, match="after end_ts"):
        _run(o, late, q)
    f = _fills([(T0 + pd.Timedelta("30s"), "A", 1, 100.1, 0.0), (T0 + pd.Timedelta("30s"), "Z", 1, 1.0, 0.0)])
    _run(o, f, q)
    assert "1 fills belong to no parent order" in capsys.readouterr().err
    ep = pd.Series([1746057600.25, 1746057601.75], name="ts")
    assert tca.parse_time(ep).tolist() == [pd.Timestamp("2025-05-01 00:00:00.25", tz="UTC"),
                                           pd.Timestamp("2025-05-01 00:00:01.75", tz="UTC")]
    with pytest.raises(SystemExit, match="missing timestamps"):
        tca.parse_time(pd.Series([1746057600.0, np.nan], name="ts"))
    assert tca.side_sign(pd.Series([1.0, -1.0])).tolist() == [1.0, -1.0]


def test_loaders_reject_unusable_rows(tmp_path):
    (tmp_path / "f.csv").write_text("ts_fill,order_id,qty,price,fee\n2025-05-12T14:00:00Z,A,1,,0\n")
    with pytest.raises(SystemExit, match="missing quantity or price"):
        tca.load_fills(tmp_path / "f.csv")
    (tmp_path / "o.csv").write_text("order_id,side,target_qty,arrival_ts\nA,buy,0,2025-05-12T14:00:00Z\n")
    with pytest.raises(SystemExit, match="target_qty must be > 0"):
        tca.load_orders(tmp_path / "o.csv")
    (tmp_path / "o.csv").write_text("order_id,side,target_qty,decision_ts,arrival_ts,end_ts\n"
                                    "A,buy,1,,2025-05-12T14:00:00Z,\n")
    o = tca.load_orders(tmp_path / "o.csv")                 # blank optional times: defaults, not errors
    assert o.decision_ts.iloc[0] == o.arrival_ts.iloc[0] and pd.isna(o.end_ts.iloc[0])


def test_vwap_window_holds_the_last_fill_when_end_is_the_last_fill():
    """Without end_ts the window ends at the last fill: that fill's own print must be in the
    market volume, or participation can exceed 100%."""
    q = _quotes([(T0, 100.0)], half_spread=0.05)
    tr = pd.DataFrame({"_ts": [T0 + pd.Timedelta(seconds=s) for s in (10, 20, 30)],
                       "_p": [100.0, 100.2, 100.4], "_q": [1.0, 3.0, 3.0]})
    o = _orders([("V", "buy", 6, T0, T0, pd.NaT)])
    f = _fills([(T0 + pd.Timedelta(seconds=20), "V", 3, 100.2, 0.0),
                (T0 + pd.Timedelta(seconds=30), "V", 3, 100.4, 0.0)])
    oo = o.assign(side=tca.side_sign(o["side"]))
    r = tca.shortfall(oo, f, tca.Market(quotes=q, trades=tr)).iloc[0]
    assert r.market_volume == 7.0 and r.participation == pytest.approx(6 / 7)   # was 6 / 4 = 150%


def test_one_bar_interval_vwap_equals_binance_kline():
    a = pd.read_parquet(FIX / "binance_btcusdt_aggtrades_2025-05-01_0000-0030.parquet")
    k = pd.read_csv(FIX / "binance_btcusdt_klines5m_2025-05-01_0000-0030.csv")
    tr = pd.DataFrame({"_ts": pd.to_datetime(a.transact_time, unit="ms", utc=True),
                       "_p": a.price, "_q": a.quantity})
    m = tca.Market(quotes=_quotes([(pd.Timestamp("2025-05-01", tz="UTC"), 94125.0)]), trades=tr)
    start = pd.Timestamp("2025-05-01 00:00", tz="UTC")
    rel = []
    for i in range(len(k)):
        vw, vol, _ = m.interval_vwap(start + pd.Timedelta(minutes=5 * i), start + pd.Timedelta(minutes=5 * (i + 1)))
        rel.append(abs(vw / (k.quote_volume[i] / k.volume[i]) - 1))
    assert max(rel) < 1e-9
    print(f"one-bar VWAP from aggTrades vs kline quote_volume/volume: max rel error {max(rel):.1e} "
          f"over {len(k)} bars")


def test_square_root_law_by_hand_and_fit_recovers_exponent():
    est = tca.sqrt_law_bps(qty=50, adv=200000, daily_vol=0.03, spread_bps=0.2)
    assert est == pytest.approx(0.1 + 0.03 * (50 / 200000) ** 0.5 * 1e4)    # 4.843 bps
    rng = np.random.default_rng(5)
    n = 3000
    x = 10 ** rng.uniform(-4, -1, n)
    sig = rng.uniform(0.02, 0.05, n)
    cost = 0.8 * sig * x ** 0.5 * 1e4 + rng.normal(0, 3, n)                 # noisy, some negative
    fit = tca.fit_impact(x, sig, cost)
    assert abs(fit["delta"] - 0.5) < 0.05 and abs(fit["Y"] - 0.8) < 0.1
    print(f"pretrade 50 of 200,000 ADV, 3% daily vol, 0.2 bps spread: {est:.2f} bps; "
          f"fit on {n} simulated orders: delta {fit['delta']:.3f} (true 0.5), Y {fit['Y']:.3f} (true 0.8)")


EVAL = Path(__file__).parent / "fixtures" / "execution-tca"


def test_mixed_buys_and_sells_worked_example(tmp_path):
    out = tmp_path / "r.json"
    tca.main(["analyse", "--fills", str(EVAL / "fills.csv"), "--orders", str(EVAL / "orders.csv"),
              "--quotes", str(EVAL / "quotes.csv"), "--json", str(out)])
    r = json.loads(out.read_text())
    agg = r["aggregate"]
    per = {o["order_id"]: o for o in r["orders"]}
    assert agg["notional_weighted_bps"]["total"] == pytest.approx(9.13, abs=0.005)
    assert all(o["total_bps"] > 0 for o in per.values())
    print(f"eval example: notional-weighted IS {agg['notional_weighted_bps']['total']:.2f} bps "
          f"(total cost {agg['total_cost']:,.2f} on {agg['paper_notional']:,.0f}); simple mean "
          f"{agg['simple_mean_total_bps']:.2f}; A {per['A']['total_bps']:.2f}, B {per['B']['total_bps']:.2f}, "
          f"C {per['C']['total_bps']:.2f} bps; buys {agg['buy_notional_weighted_total_bps']:.2f}, "
          f"sells {agg['sell_notional_weighted_total_bps']:.2f}")


@pytest.mark.network
def test_demo_on_free_sample_and_vwap_matches_aperiodic(tmp_path):
    import qsio
    out = tmp_path / "r.json"
    tca.main(["analyse", "--demo", "--source", "aperiodic", "--sample", "btc-5m", "--json", str(out)])
    r = json.loads(out.read_text())
    o = {x["order_id"]: x for x in r["orders"]}
    assert o["D1"]["fill_rate"] == 1.0 and o["D2"]["filled_qty"] == 5.0
    vw = qsio.fetch_aperiodic("vwap", sample="btc-5m")
    a = pd.read_parquet(FIX / "binance_btcusdt_aggtrades_2025-05-01_0000-0030.parquet")
    bar0 = a[a.transact_time < 1746057600000 + 300000]
    mine = (bar0.price * bar0.quantity).sum() / bar0.quantity.sum()
    rel = abs(mine / vw.vwap.iloc[0] - 1)
    assert rel < 1e-6
    print(f"demo: notional-weighted IS {r['aggregate']['notional_weighted_bps']['total']:.2f} bps; "
          f"Binance aggTrades VWAP of 2025-05-01 00:00 bar vs Aperiodic vwap: rel {rel:.1e}")


def test_high_participation_flags_the_vwap_benchmark(capsys):
    q = _quotes([(T0, 100.0)], half_spread=0.05)
    tr = pd.DataFrame({"_ts": [T0 + pd.Timedelta(seconds=s) for s in (10, 20, 30)],
                       "_p": [100.0, 100.2, 100.4], "_q": [1.0, 6.0, 1.0]})
    o = _orders([("V", "buy", 6, T0, T0, T0 + pd.Timedelta("1min"))])
    f = _fills([(T0 + pd.Timedelta(seconds=20), "V", 6, 100.2, 0.0)])   # our 6 are the market's 6
    oo = o.assign(side=tca.side_sign(o["side"]))
    per = tca.shortfall(oo, f, tca.Market(quotes=q, trades=tr))
    text = tca.render(per, tca.aggregate(per), "quotes", "test")
    r = per.iloc[0]
    assert r.participation == pytest.approx(0.75) and "VWAP caution" in text
    assert abs(r.vs_vwap_bps) < r.vs_arrival_bps
    print(f"participation {r.participation:.0%}: vs VWAP {r.vs_vwap_bps:.2f} bps, vs arrival "
          f"{r.vs_arrival_bps:.2f} bps; flagged above 10% of window volume")


# ------------------------------------------------------ regressions (review 2, 2026-11-26)

def test_wagner_glass_kissell_split_has_the_same_total():
    """Kissell (after Wagner and Glass 2001) charges delay on the filled quantity and marks the
    unfilled part from the decision mid. On the eval's order C (12 of 15 filled) the two splits
    swap 1.70 and 2.12 bps between delay and opportunity; the total is the same."""
    o = tca.load_orders(EVAL / "orders.csv")
    per = tca.shortfall(o, tca.load_fills(EVAL / "fills.csv"),
                        tca.Market(quotes=pd.read_csv(EVAL / "quotes.csv")))
    c = per.set_index("order_id").loc["C"]
    print(f"order C: delay {c.delay_bps:.2f} + opportunity {c.opportunity_bps:.2f} (from arrival) = "
          f"delay on filled {c.delay_on_filled_bps:.2f} + opportunity {c.opportunity_from_decision_bps:.2f} "
          f"(from decision); total {c.total_bps:.2f} bps")
    assert (round(c.delay_bps, 2), round(c.opportunity_bps, 2)) == (2.12, 1.70)
    assert (round(c.delay_on_filled_bps, 2), round(c.opportunity_from_decision_bps, 2)) == (1.70, 2.12)
    for _, r in per.iterrows():
        assert r.delay + r.opportunity == pytest.approx(r.delay_on_filled + r.opportunity_from_decision,
                                                        abs=1e-9)


def test_a_missing_bar_before_arrival_is_named_as_a_stale_benchmark(capsys):
    """With bars, the as-of join silently fell back past a missing bar. Arrival 14:15: the 14:10
    bar (closing 14:15) is missing, so the mid is the 14:05 bar's, closed 5 minutes (one whole bar)
    before arrival. With every bar present the mid used is never a whole bar old."""
    bars = pd.DataFrame({"time": pd.date_range(T0, periods=8, freq="5min"),
                         "mid": [100.0, 101, 102, 103, 104, 105, 106, 107]}).drop(index=2)
    o = _orders([("A", "buy", 1, T0 + pd.Timedelta("15min"), T0 + pd.Timedelta("15min"),
                  T0 + pd.Timedelta("30min"))]).assign(side=[1.0])
    f = _fills([(T0 + pd.Timedelta("20min"), "A", 1, 104.0, 0.0)])
    r = tca.shortfall(o, f, tca.Market(bars=bars, interval="5m")).iloc[0]
    err = capsys.readouterr().err
    assert r.arrival_mid == 101.0 and r.arrival_mid_age_s == 300.0      # the 14:05 bar, closed 14:10
    assert "A decision" in err and "A arrival" in err and "stale" in err and "A end" not in err
    full = pd.DataFrame({"time": pd.date_range(T0, periods=8, freq="5min"), "mid": 100.0})
    tca.shortfall(o, f, tca.Market(bars=full, interval="5m"))
    assert "stale" not in capsys.readouterr().err
    q = _quotes([(T0, 100.0), (T0 + pd.Timedelta("20min"), 101.0)])      # quotes stop at 14:20
    tca.shortfall(o, f, tca.Market(quotes=q))
    assert "end after the last quote" in capsys.readouterr().err


def test_vwap_window_from_an_unsorted_tape_and_bars_with_missing_values():
    """The interval VWAP is a binary search on the sorted tape (2,000 orders on 2M prints went
    from 27 s to 2 s); an unsorted tape gives the same answer. Bars with a missing vwap or
    volume leave that bar out of both sums."""
    rng = np.random.default_rng(2)
    ts = T0 + pd.to_timedelta(rng.uniform(0, 3600, 5000), unit="s")
    tr = pd.DataFrame({"_ts": ts, "_p": 100 + rng.normal(0, 1, 5000), "_q": rng.uniform(0.1, 2, 5000)})
    m = tca.Market(quotes=_quotes([(T0, 100.0)]), trades=tr)
    a, b = T0 + pd.Timedelta("10min"), T0 + pd.Timedelta("25min")
    w = tr[(tr._ts >= a) & (tr._ts < b)]
    vw, vol, _ = m.interval_vwap(a, b)
    assert vw == pytest.approx((w._p * w._q).sum() / w._q.sum(), rel=1e-12) and vol == pytest.approx(w._q.sum())
    bars = pd.DataFrame({"time": pd.date_range(T0, periods=6, freq="5min"), "close": 100.0,
                         "vwap": [100, 101, np.nan, 103, 104, 105.0], "volume": [1, 1, 5, 1, np.nan, 1.0]})
    vw, vol, _ = tca.Market(bars=bars, interval="5m").interval_vwap(T0, T0 + pd.Timedelta("30min"))
    assert vol == 4.0 and vw == pytest.approx((100 + 101 + 103 + 105) / 4)


def test_pretrade_refuses_impossible_inputs_and_takes_another_exponent(capsys):
    with pytest.raises(SystemExit, match="must be positive"):
        tca.main(["pretrade", "--qty", "-5", "--adv", "1000", "--daily-vol", "0.03", "--spread-bps", "1"])
    assert tca.main(["pretrade", "--qty", "50", "--adv", "200000", "--daily-vol", "3",
                     "--spread-bps", "0.2"]) == 0
    assert "pass a decimal" in capsys.readouterr().err
    est = tca.sqrt_law_bps(50, 200000, 0.03, 0.2, delta=0.6)        # Almgren et al. (2005): 3/5
    print(f"pretrade 50 of 200,000 ADV at delta 0.6 (3/5): {est:.2f} bps (square root: "
          f"{tca.sqrt_law_bps(50, 200000, 0.03, 0.2):.2f})")
    assert est == pytest.approx(0.1 + 0.03 * (50 / 200000) ** 0.6 * 1e4)
