# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Known-answer tests for funding-carry (settled_funding.py, carry.py).

Offline tests use synthetic settlements and estimate paths with planted answers. Network tests
fetch Aperiodic's free samples (no key) and Binance's public funding archive (data.binance.vision)
and reproduce the numbers quoted in SKILL.md. Run them with `pytest -m network -s`.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import pytest

import carry
import settled_funding as sf

ARCHIVE = "https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"


def _write_api_csv(path, times, rates):
    """Binance /fapi/v1/fundingRate shape: fundingTime in ms, fundingRate; no interval column."""
    pd.DataFrame({"fundingTime": (pd.DatetimeIndex(times).asi8 // 10**6) + 3,  # ms jitter, as Binance
                  "fundingRate": rates}).to_csv(path, index=False)


def _mixed_schedule():
    """9 settlements at 8h, then 6 at 4h, then 24 at 1h: what Binance does after a capped settlement."""
    t0 = pd.Timestamp("2026-03-01 00:00", tz="UTC")
    times, ints = [], []
    t = t0
    for h, k in ((8, 9), (4, 6), (1, 24)):
        for _ in range(k):
            t = t + pd.Timedelta(hours=h)
            times.append(t)
            ints.append(h)
    return pd.DatetimeIndex(times), np.array(ints, float)


def test_mixed_intervals_annualise_per_hour(tmp_path):
    times, ints = _mixed_schedule()
    r_hour = 0.0000125                      # the same 0.00125% an hour throughout
    rates = r_hour * ints                   # so an 8h settlement pays 8x a 1h one
    f = tmp_path / "api.csv"
    _write_api_csv(f, times, rates)
    df, notes = carry.load_settlements(str(f), "binance")
    assert df["interval_h"].tolist() == ints.tolist()       # inferred from the gaps
    _, res = carry.ledger(df, "short", notional=100_000)
    print("mixed 8h/4h/1h: APR", res["apr_simple"], "naive x3x365", res["naive_x3x365_apr"])
    assert res["apr_simple"] == pytest.approx(r_hour * 8760, abs=1e-12)       # 10.95%
    assert res["hours_covered"] == pytest.approx(ints.sum())
    assert abs(res["naive_x3x365_apr"] - res["apr_simple"]) > 0.05             # x3x365 is far off


def test_sign_and_long_short_mirror(tmp_path):
    times = pd.date_range("2026-01-01 08:00", periods=30, freq="8h", tz="UTC")
    rates = np.random.default_rng(1).normal(0.0001, 0.0002, 30)
    df = pd.DataFrame({"settle_ts": times, "rate": rates, "interval_h": 8.0})
    lo, rl = carry.ledger(df, "long", notional=50_000)
    sh, rs = carry.ledger(df, "short", notional=50_000)
    assert np.allclose(lo["payment"] + sh["payment"], 0.0, atol=1e-12)
    pos = df["rate"] > 0
    assert (sh.loc[pos, "payment"] > 0).all() and (lo.loc[pos, "payment"] < 0).all()  # longs pay shorts
    assert rl["apr_simple"] == pytest.approx(-rs["apr_simple"], abs=1e-15)


def test_hyperliquid_hourly_equals_binance_8h_on_same_premium():
    """Hyperliquid pays 1/8 of an 8h rate every hour; Binance pays the 8h rate every 8h."""
    rng = np.random.default_rng(7)
    rate8 = rng.normal(0.0001, 0.00005, 90)                        # 90 eight-hour periods
    t8 = pd.date_range("2026-07-01 08:00", periods=90, freq="8h", tz="UTC")
    t1 = pd.date_range("2026-07-01 01:00", periods=720, freq="1h", tz="UTC")
    bn = pd.DataFrame({"settle_ts": t8, "rate": rate8, "interval_h": 8.0})
    hl = pd.DataFrame({"settle_ts": t1, "rate": np.repeat(rate8 / 8, 8), "interval_h": 1.0})
    a = carry.ledger(bn, "short", notional=1.0)[1]["apr_simple"]
    b = carry.ledger(hl, "short", notional=1.0)[1]["apr_simple"]
    print("same premium path: Binance 8h APR", a, "Hyperliquid 1h APR", b)
    assert a == pytest.approx(b, abs=1e-12)
    q = {r["name"]: r for r in carry.quote(["hyperliquid=0.0013%@1", "binance=0.01%@8"])}
    print("quotes per 8h:", q["hyperliquid"]["per_8h"], q["binance"]["per_8h"])
    assert q["hyperliquid"]["per_8h"] == pytest.approx(0.000104)          # 0.0104% per 8h
    assert q["binance"]["apr_simple"] == pytest.approx(0.1095)           # 10.95% a year
    base = carry.quote(["hyperliquid_baseline=0.0000125@1"])[0]
    print("Hyperliquid interest-only hour 0.0000125 per 8h:", base["per_8h"])
    assert base["per_8h"] == pytest.approx(0.0001)                       # = Binance's 0.01% per 8h


def _estimate_bars():
    """5m running estimate: it drifts during each 8h interval and resets after the settlement."""
    bars = pd.DataFrame({"time": pd.date_range("2026-02-01", periods=3 * 96, freq="5min", tz="UTC")})
    k = np.arange(len(bars))
    pos_in_interval = k % 96                                         # 96 bars per 8h
    period = k // 96
    bars["funding_rate"] = 0.00002 * period + 0.000001 * pos_in_interval
    bars["funding_rate_update_frequency"] = 1 / 60
    return bars


def test_settled_is_the_bar_that_ends_at_the_settlement():
    bars = _estimate_bars()
    sched = sf.fixed_schedule(bars["time"].iloc[0], bars["time"].iloc[-1] + pd.Timedelta("5min"), 8)
    m = sf.rebuild(bars, sched, pd.Timedelta("5min"), updates_col="funding_rate_update_frequency")
    ok = m[m["status"] == "ok"]
    # planted: the estimate at the last bar of period p is 0.00002 p + 0.000095
    expected = [0.00002 * p + 0.000095 for p in range(len(ok))]
    assert m["status"].tolist() == ["missing", "ok", "ok"]          # 00:00 needs the previous day
    assert np.allclose(ok["rate"].values, expected, atol=1e-15)
    assert not np.allclose(ok["rate_labelled"].values, expected, atol=1e-6)   # the wrong bar


def test_no_update_and_missing_are_flagged():
    bars = _estimate_bars()
    bars.loc[(bars["time"] >= "2026-02-01 08:00") & (bars["time"] < "2026-02-01 16:00"),
             "funding_rate_update_frequency"] = 0.0
    sched = sf.fixed_schedule(bars["time"].iloc[0], bars["time"].iloc[-1] + pd.Timedelta("5min"), 8)
    m = sf.rebuild(bars, sched, pd.Timedelta("5min"), updates_col="funding_rate_update_frequency")
    assert m.set_index(m["settle_ts"].dt.strftime("%H:%M"))["status"].to_dict() == \
        {"00:00": "missing", "08:00": "ok", "16:00": "no_update"}


def test_basis_trade_parts_add_up():
    r = carry.basis_trade(qty=2, spot_entry=100_000, spot_exit=104_000, perp_entry=100_080,
                          perp_exit=104_020, funding_received=350.0, fee_bps=4,
                          spot_financing_apr=0.05, days=30)
    assert r["basis_change"] == pytest.approx((80 - 20) * 2)
    assert r["total"] == pytest.approx(r["check_leg_by_leg"], abs=1e-9)
    assert r["total"] == pytest.approx(r["funding"] + r["basis_change"] + r["fees"] + r["spot_financing"])


def test_ledger_cli_on_api_export(tmp_path, capsys):
    times = pd.date_range("2026-03-01 04:00", periods=60, freq="4h", tz="UTC")
    f = tmp_path / "api.csv"
    _write_api_csv(f, times, np.full(60, -0.0002))
    assert carry.main(["ledger", "--input", str(f), "--side", "short", "--notional", "1000"]) == 0
    out = capsys.readouterr().out
    assert "The short paid 1.2000%" in out and "x 3 x 365" in out


# ---------------------------------------------------------------- network (free samples, archive)

def _archive(symbol: str, month: str) -> pd.DataFrame:
    raw = urllib.request.urlopen(ARCHIVE.format(s=symbol, m=month), timeout=60).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    return pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))


@pytest.mark.network
def test_btc_may_2025_rebuild_matches_binance_archive(tmp_path):
    import qsio
    bars = qsio.fetch_aperiodic("funding", sample="btc-5m")
    hist = tmp_path / "fr.csv"
    _archive("BTCUSDT", "2025-05").to_csv(hist, index=False)
    sched, _ = sf.load_venue_history(str(hist), 8)
    m = sf.rebuild(bars, sched, pd.Timedelta("5min"), updates_col="funding_rate_update_frequency")
    v = sf.validate(m, 1e-6)
    s = sf.summarize(m, bars, "funding_rate", "funding_rate_update_frequency")
    print("BTC May 2025: within 1e-6", v["within_tol"], "of", v["compared"], "max err", v["max_abs_err"],
          "| labelled bar share", round(v["labelled_bar_share_within_tol"], 3),
          "| mean settled", s["mean_rate_per_settlement"], "APR", round(s["apr_simple"], 4),
          "| mean of all estimates APR", round(s["naive_mean_of_all_estimates_apr"], 4),
          "| archive mean", v["venue_mean_rate"], "| no-update settlements", s["no_update"], "at",
          m.loc[m["status"] == "no_update", "venue_rate"].tolist())
    assert v["compared"] == 92 and v["within_tol"] == 91                  # 91 of 92
    assert v["share_within_tol"] >= 0.95 and v["max_abs_err"] < 2e-6
    assert round(v["labelled_bar_share_within_tol"], 2) == 0.68          # the wrong bar: 69% at best
    assert round(s["mean_rate_per_settlement"] * 100, 4) == 0.0046       # 0.0046% per 8h
    assert round(s["apr_simple"], 3) == 0.051                             # 5.1% a year
    assert round(s["naive_mean_of_all_estimates_apr"], 3) == 0.053       # 5.3% from every estimate
    assert s["no_update"] == 2 and all(m.loc[m["status"] == "no_update", "venue_rate"] == 0.0001)


@pytest.mark.network
def test_nvda_july_2026_zeros_are_real_zeros(tmp_path):
    import qsio
    bars = qsio.fetch_aperiodic("funding", sample="nvda-1h")
    s0 = sf.summarize(sf.rebuild(bars, sf.fixed_schedule(bars["time"].iloc[0],
                      bars["time"].iloc[-1] + pd.Timedelta("1h"), 8), pd.Timedelta("1h"),
                      updates_col="funding_rate_update_frequency"),
                      bars, "funding_rate", "funding_rate_update_frequency")
    hist = tmp_path / "nvda.csv"
    arch = _archive("NVDAUSDT", "2026-07")
    arch.to_csv(hist, index=False)
    sched, _ = sf.load_venue_history(str(hist), 8)
    m = sf.rebuild(bars, sched, pd.Timedelta("1h"), updates_col="funding_rate_update_frequency")
    v = sf.validate(m, 1e-6)
    print("NVDA July 2026: zero bars", s0["estimate_bars_zero_share"], "no-update bars",
          round(s0["estimate_bars_no_update_share"], 3), "| archive zero share",
          round((arch["last_funding_rate"] == 0).mean(), 3), "| rebuilt zeros confirmed",
          v["zeros_confirmed_by_venue"], "of", v["rebuilt_zeros"], "| within 1e-6", v["within_tol"],
          "of", v["compared"])
    assert round(s0["estimate_bars_zero_share"], 2) == 0.75              # 75% of hours read zero
    assert round(s0["estimate_bars_no_update_share"], 2) == 0.66         # 66% had no update
    assert round((arch["last_funding_rate"] == 0).mean(), 2) == 0.75     # Binance settled zero 75%
    assert v["rebuilt_zeros"] == 69 and v["zeros_confirmed_by_venue"] == 69


@pytest.mark.network
def test_trump_march_2026_four_hour_contract(tmp_path):
    arch = _archive("TRUMPUSDT", "2026-03")
    f = tmp_path / "api.csv"           # the API shape: no interval column
    pd.DataFrame({"fundingTime": arch["calc_time"], "fundingRate": arch["last_funding_rate"]}).to_csv(f, index=False)
    df, _ = carry.load_settlements(str(f), "binance")
    assert (df["interval_h"] == arch["funding_interval_hours"]).all()     # inferred = archive's 4h
    _, r = carry.ledger(df, "short", notional=100_000)
    print("TRUMPUSDT March 2026 short:", r["settlements"], "settlements", r["intervals_h"],
          "paid", r["side_return_on_notional"], "=", r["payment_total"], "| APR", round(r["apr_simple"], 4),
          "| naive x3x365", round(r["naive_x3x365_apr"], 4), "| hours", r["hours_covered"],
          "| share of rates negative", round(1 - r["share_positive_rates"], 2))
    assert r["settlements"] == 186 and r["hours_covered"] == 744
    assert round(r["side_return_on_notional"], 4) == -0.0455             # the short paid 4.55%
    assert round(r["payment_total"]) == -4547
    assert round(r["apr_simple"], 3) == -0.535                            # -53.5% a year
    assert round(r["naive_x3x365_apr"], 3) == -0.268                      # x3x365: -26.8%, half
    assert round(1 - r["share_positive_rates"], 2) == 0.97                # 97% negative: the short paid


# ------------------------------------------------- the eval cases' data: their expected outcomes

from pathlib import Path  # noqa: E402

EVALS = Path(__file__).resolve().parents[1] / "plugins" / "quant-crypto-perps" / "evals"


def test_eval_trump_export_short_paid():
    df, _ = carry.load_settlements(str(EVALS / "funding-carry--short-4h-carry" / "data" /
                                       "TRUMPUSDT_funding_2026-03.csv"), "binance")
    _, r = carry.ledger(df, "short", notional=100_000)
    print("eval TRUMP: APR", round(r["apr_simple"], 4), "paid", round(r["payment_total"], 2),
          "naive", round(r["naive_x3x365_apr"], 4))
    assert round(r["apr_simple"], 3) == -0.535 and round(r["payment_total"]) == -4547


def test_eval_nvda_zeros_confirmed_and_long_paid():
    d = EVALS / "funding-carry--nvda-zeros" / "data"
    bars = pd.read_csv(d / "nvda_funding_1h_2026-07.csv", parse_dates=["time"])
    sched, _ = sf.load_venue_history(str(d / "NVDAUSDT-fundingRate-2026-07.csv"), 8)
    m = sf.rebuild(bars, sched, pd.Timedelta("1h"), updates_col="funding_rate_update_frequency")
    v = sf.validate(m, 1e-6)
    df, _ = carry.load_settlements(str(d / "NVDAUSDT-fundingRate-2026-07.csv"), "binance")
    _, r = carry.ledger(df, "long", notional=1.0)
    nz = df.loc[df["rate"] != 0, "rate"].mean() * 1095
    print("eval NVDA: zeros confirmed", v["zeros_confirmed_by_venue"], "of", v["rebuilt_zeros"],
          "| long paid", round(-r["side_return_on_notional"], 5), "APR", round(r["apr_simple"], 4),
          "| zeros dropped", round(nz, 4), "| hourly bars x 8760", round(bars["funding_rate"].mean() * 8760, 3))
    assert v["zeros_confirmed_by_venue"] == v["rebuilt_zeros"] == 69
    assert round(r["apr_simple"], 3) == -0.031 and round(nz, 3) == 0.127


# ------------------------------------------------------ regressions (review 2026-11-26)

import json  # noqa: E402


def test_ledger_refuses_running_estimate_bars(tmp_path):
    """Estimate bars passed as settlements counted every bar as a payment (NVDA: -27% a year
    instead of -3.1%; BTC 5m: 691%). They must be sent to settled_funding.py instead."""
    d = EVALS / "funding-carry--nvda-zeros" / "data"
    with pytest.raises(SystemExit, match="settled_funding.py"):
        carry.load_settlements(str(d / "nvda_funding_1h_2026-07.csv"), "binance")
    bars = _estimate_bars()[["time", "funding_rate"]]        # no update column: 5 minutes apart
    f = tmp_path / "bars.csv"
    bars.to_csv(f, index=False)
    with pytest.raises(SystemExit, match="running-estimate bar schema"):   # time + funding_rate
        carry.load_settlements(str(f), "binance")


def test_default_window_keeps_the_settlement_at_the_last_bar_close(tmp_path, capsys):
    """Without --end the window ran to the last bar's close EXCLUSIVE, dropping the settlement
    that the last bar holds (2025-06-01 00:00 = the bar stamped 2025-05-31 23:55)."""
    src = EVALS / "funding-carry--aperiodic-estimate-bars" / "data" / "btc_funding_5m_2025-05-20_31.csv"
    out = tmp_path / "settled.csv"
    assert sf.main(["--input", str(src), "--venue", "binance", "--out", str(out)]) == 0
    capsys.readouterr()
    rows = pd.read_csv(out, parse_dates=["settle_ts"]).set_index("settle_ts")
    last = rows.loc[pd.Timestamp("2025-06-01 00:00", tz="UTC")]
    assert last["status"] == "ok" and last["rate"] == -5.68e-06
    df, _ = carry.load_settlements(str(out), "binance")
    _, r = carry.ledger(df, "short", notional=5_000_000)
    assert r["settlements"] == 36 and round(r["payment_total"], 2) == 11139.35


def test_missing_settlement_is_flagged_when_the_interval_is_inferred(tmp_path):
    """A dropped 8h settlement used to be read as one 16h interval, so no gap was ever flagged."""
    times = pd.date_range("2026-01-01 08:00", periods=30, freq="8h", tz="UTC").delete(10)
    f = tmp_path / "api.csv"
    _write_api_csv(f, times, np.full(29, 0.0001))
    df, notes = carry.load_settlements(str(f), "binance")
    assert set(df["interval_h"]) == {8.0}
    _, r = carry.ledger(df, "short", notional=1.0)
    assert r["gaps_longer_than_interval"] == 1 and r["hours_covered"] == 29 * 8


def test_okx_json_uses_the_realized_rate_and_string_epochs(tmp_path):
    t = pd.date_range("2026-03-01 08:00", periods=6, freq="8h", tz="UTC")
    data = [{"instId": "BTC-USDT-SWAP", "fundingTime": str(x.value // 10**6), "fundingRate": "0.0003",
             "realizedRate": "0.0001", "method": "current_period"} for x in t]
    f = tmp_path / "okx.json"
    f.write_text(json.dumps({"code": "0", "msg": "", "data": data[::-1]}))   # OKX sends newest first
    df, notes = carry.load_settlements(str(f), "okx")
    assert df["settle_ts"].tolist() == list(t) and (df["rate"] == 0.0001).all()
    assert any("realizedRate" in n for n in notes)
    hl = tmp_path / "hl.json"                                  # Hyperliquid fundingHistory: a list
    hl.write_text(json.dumps([{"coin": "BTC", "fundingRate": "0.0000125", "premium": "0.0",
                               "time": int(x.value // 10**6)} for x in
                              pd.date_range("2026-03-01 01:00", periods=24, freq="1h", tz="UTC")]))
    df, _ = carry.load_settlements(str(hl), "hyperliquid")
    _, r = carry.ledger(df, "short", notional=1.0)
    assert r["settlements"] == 24 and r["apr_simple"] == pytest.approx(0.0000125 * 8760)


def test_mean_rate_per_hour_is_time_weighted():
    """9 x 8h at 0.01% then 24 x 1h at 0.01%: per hour it is 72 + 24 hours. An unweighted mean
    of per-settlement hourly rates would let the 1h settlements dominate."""
    times, ints = _mixed_schedule()
    times, ints = times[np.r_[0:9, 15:39]], ints[np.r_[0:9, 15:39]]
    df = pd.DataFrame({"settle_ts": times, "rate": 0.0001, "interval_h": ints})
    _, r = carry.ledger(df, "long", notional=1.0)
    assert r["mean_rate_per_hour"] == pytest.approx(33 * 0.0001 / r["hours_covered"])
    assert r["mean_rate_per_hour"] * 8760 == pytest.approx(-r["apr_simple"])


def test_cli_inputs_that_cannot_give_a_number_fail_with_what_to_pass(tmp_path):
    f = tmp_path / "api.csv"
    _write_api_csv(f, pd.date_range("2026-03-01 08:00", periods=5, freq="8h", tz="UTC"), np.full(5, 1e-4))
    with pytest.raises(SystemExit, match="--notional"):
        carry.main(["ledger", "--input", str(f), "--side", "long", "--qty", "2"])
    with pytest.raises(SystemExit, match="--days"):
        carry.main(["basis-trade", "--qty", "1", "--spot-entry", "100", "--perp-entry", "101",
                    "--spot-exit", "100", "--perp-exit", "100", "--funding-received", "1",
                    "--spot-financing-apr", "0.05"])
    with pytest.raises(SystemExit, match="positive"):
        carry.quote(["x=0.01%@0"])


# ------------------------------------------------------ regressions (review 2, 2026-11-26)

def test_hourly_estimate_bars_without_their_update_column_are_refused(tmp_path):
    """The NVDA eval's hourly estimate bars, minus the update column, passed as 744 hourly
    settlements: the long 'paid' 27.3% a year instead of 3.1%, and the report called the
    nearly right x3x365 figure "not the answer". 30-minute bars passed the old 30-minute floor
    and read every interval as 0 hours."""
    d = EVALS / "funding-carry--nvda-zeros" / "data"
    bars = pd.read_csv(d / "nvda_funding_1h_2026-07.csv")[["time", "funding_rate"]]
    f = tmp_path / "bars.csv"
    bars.to_csv(f, index=False)
    with pytest.raises(SystemExit, match="running-estimate bar schema"):
        carry.load_settlements(str(f), "binance")
    wrong = -bars["funding_rate"].sum() * 8760 / 744
    _, right = carry.ledger(carry.load_settlements(str(d / "NVDAUSDT-fundingRate-2026-07.csv"),
                                                   "binance")[0], "long", notional=1.0)
    print(f"NVDA hourly bars read as settlements: long {wrong:.1%} a year; settled: "
          f"{right['apr_simple']:.1%}")
    assert round(wrong, 3) == -0.273 and round(right["apr_simple"], 3) == -0.031
    b = pd.DataFrame({"ts": pd.date_range("2025-05-20", periods=48, freq="30min", tz="UTC"),
                      "rate": 1e-4})
    b.to_csv(f, index=False)
    with pytest.raises(SystemExit, match="30 minutes apart"):
        carry.load_settlements(str(f), "binance")
    ev = pd.DataFrame({"ts_event": pd.date_range("2025-05-20 08:00", periods=3, freq="8h", tz="UTC"),
                       "funding_rate": 1e-4, "next_funding_ts": pd.Timestamp("2025-05-21", tz="UTC")})
    ev.to_csv(f, index=False)
    with pytest.raises(SystemExit, match="running-estimate updates"):
        carry.load_settlements(str(f), "binance")


def test_one_missing_settlement_on_a_4h_contract_is_flagged(tmp_path):
    """Dropping one TRUMPUSDT settlement left a 4h, 8h, 4h pattern that the inferred interval read
    as one 8h settlement, with no warning; the carry silently lost that payment."""
    src = EVALS / "funding-carry--short-4h-carry" / "data" / "TRUMPUSDT_funding_2026-03.csv"
    df, notes = carry.load_settlements(str(src), "binance")
    assert not any("possibly missing" in n for n in notes)
    f = tmp_path / "api.csv"
    pd.read_csv(src).drop(index=60).to_csv(f, index=False)
    df, notes = carry.load_settlements(str(f), "binance")
    sus = carry.suspect_missing(df["settle_ts"])
    gaps = df["settle_ts"].diff().dt.total_seconds().div(3600)
    i = int(df.index[df["settle_ts"] == sus[0]][0])
    print("TRUMPUSDT minus one settlement: gaps around it (h)", gaps.iloc[i - 1:i + 2].tolist(),
          "| flagged:", [str(x) for x in sus])
    assert gaps.iloc[i - 1:i + 2].tolist() == [4.0, 8.0, 4.0] and len(sus) == 1
    assert any("possibly missing" in n for n in notes)
    for venue_file in ("BTCUSDT-like 8h", "1h then 4h"):                # no false alarms
        h = [8] * 20 if venue_file.startswith("BTC") else [8, 8, 1, 1, 1, 4, 4, 4, 1, 1]
        t = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(np.cumsum(h), unit="h")
        assert carry.suspect_missing(pd.Series(t)) == []


def test_basis_trade_counts_only_the_holding_period(tmp_path, capsys):
    """basis-trade summed every settlement in --funding-input, so a month's file charged a 10-day
    trade a month of funding. --start/--end set the window; the return on the spot leg is shown."""
    f = tmp_path / "settled.csv"
    pd.DataFrame({"settle_ts": pd.date_range("2025-05-01", "2025-05-31 16:00", freq="8h", tz="UTC"),
                  "rate": 1e-4, "interval_h": 8.0}).to_csv(f, index=False)
    out = tmp_path / "bt.json"
    base = ["basis-trade", "--qty", "1", "--spot-entry", "100000", "--perp-entry", "100050",
            "--spot-exit", "101000", "--perp-exit", "101010", "--funding-input", str(f),
            "--fee-bps", "5", "--spot-financing-apr", "0.05"]
    assert carry.main(base + ["--json", str(out)]) == 0
    assert "every settlement" in capsys.readouterr().out
    whole = json.loads(out.read_text())
    assert carry.main(base + ["--start", "2025-05-10", "--end", "2025-05-20", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    r = json.loads(out.read_text())
    print(f"month file, no window: funding {whole['funding']:.2f}; 2025-05-10 to 2025-05-20: "
          f"funding {r['funding']:.2f} over {r['days']:g} days, total {r['total']:.2f}, "
          f"{r['return_on_spot_notional']:.4%} on the spot leg, {r['apr_simple_on_spot_notional']:.2%} a year")
    assert r["days"] == 10 and r["funding"] == pytest.approx(30 * 1e-4 * 100050)
    assert whole["funding"] == pytest.approx(93 * 1e-4 * 100050)
    assert r["total"] == pytest.approx(300.15 + 40 - 201.03 - 0.05 * 100000 * 10 / 365)
    assert r["apr_simple_on_spot_notional"] == pytest.approx(r["total"] / 100000 * 36.5)
    assert "a year simple" in text


def test_special_rate_rows_are_reported_and_carry_shown_without_them(tmp_path, capsys):
    t = pd.date_range("2026-07-01 08:00", periods=9, freq="8h", tz="UTC")
    f = tmp_path / "api.csv"
    pd.DataFrame({"fundingTime": t.asi8 // 10**6, "fundingRate": [1e-4] * 8 + [-0.002],
                  "markPrice": 200.0, "rateType": ["Regular"] * 8 + ["Special"]}).to_csv(f, index=False)
    df, _ = carry.load_settlements(str(f), "binance")
    _, r = carry.ledger(df, "long", notional=1.0)
    assert r["special_rate_rows"] == 1
    assert r["side_return_ex_special"] == pytest.approx(-8e-4)
    assert r["side_return_on_notional"] == pytest.approx(-8e-4 + 0.002)
    assert carry.main(["ledger", "--input", str(f), "--side", "long", "--notional", "1"]) == 0
    assert "Without them the long paid 0.0800%" in capsys.readouterr().out


def test_no_update_counts_are_the_direct_count():
    """rebuild() counts updates per settlement with cumulative sums (0.02 s on a year of 5m bars
    at hourly settlements, against 3 s for a mask per settlement); it must equal a direct count,
    across gaps, NaN update values and mixed intervals."""
    rng = np.random.default_rng(3)
    for trial in range(12):
        bars = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=1500, freq="5min", tz="UTC")})
        bars = bars[rng.random(len(bars)) > 0.2].reset_index(drop=True)
        bars["funding_rate"] = 1e-4
        u = (rng.random(len(bars)) > rng.uniform(0, 0.95)).astype(float)
        u[rng.random(len(bars)) < 0.05] = np.nan
        bars["upd"] = u
        sched = sf.fixed_schedule(bars.time.iloc[0] - pd.Timedelta("8h"),
                                  bars.time.iloc[-1] + pd.Timedelta("16h"), 1, inclusive="both")
        sched["interval_h"] = rng.choice([1.0, 4.0, 8.0], len(sched))
        m = sf.rebuild(bars, sched, pd.Timedelta("5min"), updates_col="upd")
        end = bars["time"] + pd.Timedelta("5min")
        direct = []
        for t, ih in zip(sched["settle_ts"], sched["interval_h"]):
            w = (end > t - pd.Timedelta(hours=ih)) & (end <= t)
            direct.append(int((bars.loc[w, "upd"].fillna(0) > 0).sum()) if w.any() else -1)
        assert m["bars_with_update"].tolist() == direct, trial


def test_bar_interval_flag_must_match_the_bars(tmp_path):
    """--bar-interval 1h on 5m bars moved every settlement onto the bar an hour earlier."""
    src = EVALS / "funding-carry--aperiodic-estimate-bars" / "data" / "btc_funding_5m_2025-05-20_31.csv"
    with pytest.raises(SystemExit, match="bars are 0 days 00:05:00 apart"):
        sf.main(["--input", str(src), "--bar-interval", "1h", "--out", str(tmp_path / "s.csv")])


def test_hyperliquid_baseline_simple_and_compounded():
    """references/venues.md: Hyperliquid's docs call 0.00125% an hour '11.6% APR' (compounded);
    simple, as this skill annualises, it is 10.95%."""
    h = 0.0000125
    print(f"Hyperliquid interest-only hour {h}: simple {h * 8760:.2%}, compounded {(1 + h) ** 8760 - 1:.2%}")
    assert round(h * 8760, 4) == 0.1095 and round((1 + h) ** 8760 - 1, 3) == 0.116
