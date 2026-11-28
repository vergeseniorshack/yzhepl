# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Known-answer tests for the aperiodic-data skill (fetch.py, to_canonical.py).

Offline tests check the column mapping and the refusal path. Network tests (-m network) check the
data facts SKILL.md states against Binance's public archive (data.binance.vision):

- bars are left-labelled: Aperiodic's BTC-USDT perp 5m bar stamped t equals Binance's kline that
  OPENS at t, on 1,152 bars over four days of May 2025;
- volume, notional and funding arrive as float32 and load as float64;
- the settled funding rate is the value in the bar that ENDS at the settlement.
"""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import qsio

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "plugins" / "aperiodic-data" / "skills" / "aperiodic-data"


def _load(name: str):
    """Import this skill's script by path, so a same-named script in another skill can't shadow it."""
    spec = importlib.util.spec_from_file_location(name, SKILL / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tc = _load("to_canonical")
fetch = _load("fetch")
BINANCE = "https://data.binance.vision/data/futures/um"


# ---------------------------------------------------------------- offline: column mapping

def _bars(n=4, dtype="float32"):
    t = pd.date_range("2025-05-01", periods=n, freq="5min")  # tz-naive, as Aperiodic ships it
    return pd.DataFrame({"time": t, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5,
                         "volume": np.array([221.954] * n, dtype=dtype),
                         "volume_notional": np.array([20893138.0] * n, dtype=dtype)})


def test_bars_keep_open_label_and_gain_known_at():
    out = tc.map_bars(_bars(), venue="binance-futures", symbol="perpetual-BTC-USDT:USDT",
                      interval="5m")
    assert str(out["time"].dt.tz) == "UTC"
    assert out["time"].iloc[0] == pd.Timestamp("2025-05-01 00:00", tz="UTC")
    assert out["known_at"].iloc[0] == pd.Timestamp("2025-05-01 00:05", tz="UTC")
    assert "notional" in out.columns and "volume_notional" not in out.columns
    assert out["volume"].dtype == "float64" and out["notional"].dtype == "float64"
    assert set(out[["venue", "symbol", "interval", "clock"]].iloc[0]) == {
        "binance-futures", "perpetual-BTC-USDT:USDT", "5m", "exchange"}


def test_receipt_time_bars_are_tagged_recv():
    out = tc.map_bars(_bars(), venue="okx-perps", symbol="x", interval="1h", clock="recv")
    assert (out["clock"] == "recv").all()
    assert out["known_at"].iloc[0] - out["time"].iloc[0] == pd.Timedelta("1h")
    with pytest.raises(ValueError, match="clock"):
        tc.map_bars(_bars(), venue="okx-perps", symbol="x", interval="1h", clock="true")


def test_to_canonical_cli_round_trip(tmp_path):
    src = tmp_path / "btc.csv"
    _bars().to_csv(src, index=False)
    dst = tmp_path / "btc_canon.parquet"
    assert tc.main(["--input", str(src), "--interval", "5m", "--venue", "binance-futures",
                    "--symbol", "perpetual-BTC-USDT:USDT", "--out", str(dst)]) == 0
    out = pd.read_parquet(dst)
    assert out["known_at"].iloc[0] == pd.Timestamp("2025-05-01 00:05", tz="UTC")
    assert "notional" in out.columns and out["notional"].dtype == "float64"


def test_epoch_number_timestamps_are_not_read_as_nanoseconds():
    """A CSV export can turn `time` into epoch milliseconds; pandas alone reads those as
    nanoseconds and lands in 1970."""
    bars = _bars()
    bars["time"] = bars["time"].dt.as_unit("ns").astype("int64") // 10**6   # ms
    out = tc.map_bars(bars, venue="binance-futures", symbol="perpetual-BTC-USDT:USDT", interval="5m")
    assert out["time"].iloc[0] == pd.Timestamp("2025-05-01 00:00", tz="UTC")
    assert out["known_at"].iloc[0] == pd.Timestamp("2025-05-01 00:05", tz="UTC")


def test_fetch_refuses_a_sample_with_a_conflicting_venue(monkeypatch, tmp_path):
    """--sample btc-5m --exchange okx-perps fetched Binance but wrote okx-perps in the provenance."""
    monkeypatch.setattr(qsio, "fetch_aperiodic", lambda *a, **k: pytest.fail("must not fetch"))
    with pytest.raises(SystemExit, match="--sample fixes"):
        fetch.main(["ohlcv", "--sample", "btc-5m", "--exchange", "okx-perps",
                    "--out", str(tmp_path / "x.parquet")])


# ---------------------------------------------------------------- offline: fetch.py

class _Refused(Exception):
    status_code = 401


def test_fetch_stops_on_401_and_points_to_pricing_without_a_price(monkeypatch, tmp_path, capsys):
    def boom(*a, **k):
        raise _Refused("401: Authorization Required")
    monkeypatch.setattr(qsio, "fetch_aperiodic", boom)
    out = tmp_path / "eth.parquet"
    code = fetch.main(["flow", "--exchange", "binance-futures", "--symbol", "perpetual-ETH-USDT:USDT",
                       "--interval", "1m", "--start", "2024-03-01", "--end", "2024-03-31",
                       "--out", str(out)])
    err = capsys.readouterr().err
    assert code == 3 and not out.exists()
    assert "does not cover" in err and "https://aperiodic.io/pricing" in err and "$" not in err


def test_fetch_writes_parquet_and_provenance(monkeypatch, tmp_path):
    bars = _bars().astype({"volume": "float64", "volume_notional": "float64"})
    bars["time"] = bars["time"].dt.tz_localize("UTC")
    monkeypatch.setattr(qsio, "fetch_aperiodic", lambda *a, **k: bars)
    out = tmp_path / "btc.parquet"
    assert fetch.main(["ohlcv", "--sample", "btc-5m", "--out", str(out)]) == 0
    prov = json.loads(Path(str(out) + ".provenance.json").read_text())
    import hashlib
    assert prov["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert prov["access"] == "free sample, no key" and prov["clock"] == "exchange"
    assert prov["bar_label"].startswith("left") and prov["rows"] == 4
    assert prov["symbol"] == "perpetual-BTC-USDT:USDT" and prov["interval"] == "5m"


def test_fetch_refuses_receipt_clock_on_free_sample():
    with pytest.raises(SystemExit, match="exchange clock"):
        fetch.main(["ohlcv", "--sample", "btc-5m", "--clock", "recv", "--out", "x.parquet"])


def test_catalog_reference_lists_the_metrics_datasets_and_no_raw_tables():
    text = (SKILL / "references" / "catalog.md").read_text()
    for ds in ["ohlcv", "vtwap", "flow", "funding", "derivative_price", "l1_liquidity",
               "l2_imbalance", "positioning"]:
        assert f"`{ds}`" in text
    assert "Raw datasets" not in text and "exchange_timestamp" not in text


def test_fetch_refuses_unknown_dataset_ids(monkeypatch, tmp_path):
    """A tick table or a typo reached the SDK and died with a 404 traceback. This skill covers the
    metrics datasets only, so every other id stops with the list of valid ones."""
    monkeypatch.setattr(qsio, "fetch_aperiodic", lambda *a, **k: pytest.fail("must not fetch"))
    out = str(tmp_path / "x.parquet")
    for ds in ("trades", "raw:trades", "funding_rate", "fundng"):
        with pytest.raises(SystemExit, match=f"unknown metrics dataset '{ds}'"):
            fetch.main([ds, "--sample", "btc-5m", "--out", out])
    catalog = (SKILL / "references" / "catalog.md").read_text()
    for ds in fetch.METRICS - {"vwap", "twap"}:                    # the SDK's helpers read vtwap
        assert f"| `{ds}` |" in catalog, ds


class _NotFound(Exception):
    status_code = 404


def test_fetch_turns_a_404_into_a_message(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise _NotFound("404: Not Found")
    monkeypatch.setattr(qsio, "fetch_aperiodic", boom)
    with pytest.raises(SystemExit, match="HTTP 404"):
        fetch.main(["ohlcv", "--exchange", "binance-futures", "--symbol", "perpetual-NOPE-USDT:USDT",
                    "--interval", "1h", "--start", "2026-07-01", "--end", "2026-07-02",
                    "--out", str(tmp_path / "x.parquet")])


MCP_TOOLS = ROOT / "plugins" / "aperiodic-data" / "evals" / "aperiodic-data--outside-free-slice" / \
    "mocks" / "aperiodic" / "_tools.json"


def test_skill_names_the_mcp_servers_tools_as_the_server_describes_them():
    """Every MCP tool SKILL.md names exists in the server's listing (saved 2026-11-25), and the
    listing says what SKILL.md says of it: URLs valid one hour, live_feed needs an API key."""
    tools = {t["name"]: t["description"] for t in json.loads(MCP_TOOLS.read_text())["tools"]}
    text = " ".join((SKILL / "SKILL.md").read_text().split())
    named = {n for n in tools if f"`{n}`" in text}
    print(f"\nSKILL.md names {sorted(named)} of the server's {sorted(tools)}")
    assert named == set(tools)
    assert "valid one hour" in tools["get_data"] and "valid one hour" in text
    assert "API key" in tools["live_feed"]

# ---------------------------------------------------------------- network: known answers

def _get(url: str, cache: Path) -> bytes:
    f = cache / url.rsplit("/", 1)[-1].replace("?", "_")
    if not f.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "quant-skills-tests"})
        with urllib.request.urlopen(req, timeout=60) as r:
            f.write_bytes(r.read())
    return f.read_bytes()


def _zip_csv(raw: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    return pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    d = tmp_path_factory.mktemp("aperiodic_net")
    old = qsio._CACHE
    qsio._CACHE = d / "qsio"
    yield d
    qsio._CACHE = old


@pytest.mark.network
def test_bars_are_left_labelled_against_binance_archive(net):
    ap = qsio.fetch_aperiodic("ohlcv", sample="btc-5m")
    rows = []
    for day in ["01", "05", "15", "31"]:
        k = _zip_csv(_get(f"{BINANCE}/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2025-05-{day}.zip", net))
        k["time"] = pd.to_datetime(k["open_time"], unit="ms", utc=True)
        rows.append(k[["time", "open", "high", "low", "close", "volume"]])
    bn = pd.concat(rows)
    j = ap.merge(bn, on="time", suffixes=("", "_b"))
    ohlc = ((j.open == j.open_b) & (j.high == j.high_b) & (j.low == j.low_b) & (j.close == j.close_b))
    rel = (j.volume - j.volume_b).abs() / j.volume_b
    off = rel[rel > 1e-6]
    shifted = ap.assign(time=ap.time + pd.Timedelta("5min")).merge(bn, on="time", suffixes=("", "_b"))
    right_share = (shifted.close == shifted.close_b).mean()
    print(f"\nbars compared {len(j):,}; OHLC exact on {int(ohlc.sum())} of {len(j)}; "
          f"volume within 1e-6 on {int((rel <= 1e-6).sum())}; {len(off)} bars lower by "
          f"{off.min():.2%} to {off.max():.2%}; right-label close match {right_share:.2%}")
    assert len(j) == 1152 and ohlc.all()
    assert (rel <= 1e-6).mean() >= 0.99 and rel.max() < 0.005
    assert right_share < 0.01


@pytest.mark.network
def test_float32_on_the_wire_float64_after_load(net):
    df = qsio.fetch_aperiodic("ohlcv", sample="btc-5m")
    fu = qsio.fetch_aperiodic("funding", sample="btc-5m")
    assert all(df[c].dtype == "float64" for c in df.columns if c != "time")
    assert fu["funding_rate"].dtype == "float64"
    f32 = sorted({f.name for p in (qsio._CACHE).glob("*.parquet") for f in pq.read_schema(p)
                  if str(f.type) == "float"})
    print(f"\nfloat32 columns as shipped: {f32}")
    assert {"volume", "volume_notional", "funding_rate"} <= set(f32)


@pytest.mark.network
def test_settled_funding_is_the_bar_that_ends_at_settlement(net):
    fu = qsio.fetch_aperiodic("funding", sample="btc-5m").set_index("time")["funding_rate"]
    st = _zip_csv(_get(f"{BINANCE}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2025-05.zip", net))
    st["settle"] = pd.to_datetime(st["calc_time"] // 1000 * 1000, unit="ms", utc=True).dt.floor("1h")
    st = st[st.settle > pd.Timestamp("2025-05-01", tz="UTC")]  # 00:00 1 May needs an April bar
    end_bar = fu.reindex(st.settle - pd.Timedelta("5min")).to_numpy()
    lab_bar = fu.reindex(st.settle).to_numpy()
    paid = st["last_funding_rate"].to_numpy()
    e_end, e_lab = np.abs(end_bar - paid), np.abs(lab_bar - paid)
    n = len(st)
    print(f"\nsettlements {n}; bar ENDING at settlement within 1e-6: {int((e_end < 1e-6).sum())} of {n} "
          f"(max err {np.nanmax(e_end):.1e}); bar LABELLED at settlement: {int((e_lab < 1e-6).sum())} of {n}; "
          f"settled-rate APR {paid.mean() * 3 * 365:.1%}, mean of every 5m estimate "
          f"{fu.mean() * 3 * 365:.1%}")
    assert (e_end < 1e-6).mean() >= 0.95 and np.nanmax(e_end) < 2e-6
    assert (e_lab < 1e-6).sum() < (e_end < 1e-6).sum()


@pytest.mark.network
def test_snapshot_fields_are_taken_inside_the_same_bar(net):
    px = qsio.fetch_aperiodic("ohlcv", sample="btc-5m")
    dp = qsio.fetch_aperiodic("derivative_price", sample="btc-5m")[["time", "last_price"]]
    j = px.merge(dp, on="time")
    inside = ((j.last_price >= j.low) & (j.last_price <= j.high)).mean()
    lp, lo, hi = j.last_price.to_numpy()[1:], j.low.to_numpy()[:-1], j.high.to_numpy()[:-1]
    inside_prev = ((lp >= lo) & (lp <= hi)).mean()
    exact = (j.last_price == j.close).mean()
    print(f"\nderivative_price.last_price inside the SAME bar's low-high on {inside:.1%} of {len(j)} "
          f"bars, inside the previous bar's on {inside_prev:.1%}; equal to that bar's close on {exact:.1%}")
    assert inside == 1.0 and inside_prev < 0.6


@pytest.mark.network
def test_free_slices_are_the_ones_aperiodic_publishes(net):
    with urllib.request.urlopen("https://aperiodic.io/llms.txt", timeout=60) as r:
        text = r.read().decode()
    claims = ["perpetual-BTC-USDT:USDT, 2025-05-01 to 2025-05-31, 5m",
              "2026-07-01 to 2026-07-31, 1h", "Q3 2026 on BTC, ETH, SOL and 10 RWA perps",
              "one file per month before 2026-08-01, one per day after"]
    for c in claims:
        print(f"\nllms.txt states: {c}")
        assert c in text, c
    for name, s in qsio.FREE_SAMPLES.items():
        assert s["start"] in text and s["end"] in text, name


# ---------------------------------------------------------------- the eval cases' known answers

EVALS = ROOT / "plugins" / "aperiodic-data" / "evals"


def test_eval_settled_funding_answers_come_from_the_bar_that_ends_at_settlement():
    f = pd.read_csv(EVALS / "aperiodic-data--settled-funding-bar" / "data" /
                    "btc_funding_5m_2025-05-01_07.csv", parse_dates=["time"]).set_index("time")
    r = f["funding_rate"]
    settles = pd.date_range("2025-05-01 08:00", "2025-05-08 00:00", freq="8h")
    end_bar = pd.Series(r.reindex(settles - pd.Timedelta("5min")).to_numpy(), index=settles)
    lab_bar = r.reindex(settles)
    print(f"\n{len(settles)} settlements; end-bar mean {end_bar.mean():.4e} "
          f"(annualized {end_bar.mean() * 3 * 365:.2%}); rows stamped at the settlement leave "
          f"{int(lab_bar.isna().sum())} missing")
    assert len(settles) == 21 and end_bar.notna().all()
    assert end_bar[pd.Timestamp("2025-05-02 16:00")] == pytest.approx(-8.689e-05, abs=1e-12)
    assert lab_bar[pd.Timestamp("2025-05-02 16:00")] == pytest.approx(-8.542e-05, abs=1e-12)
    assert end_bar[pd.Timestamp("2025-05-05 08:00")] == pytest.approx(3.714e-05, abs=1e-12)
    assert end_bar[pd.Timestamp("2025-05-08 00:00")] == pytest.approx(2.261e-05, abs=1e-12)


def test_eval_hourly_signal_enters_at_the_open_after_the_signal_bar_closes():
    text = (EVALS / "aperiodic-data--hourly-signal-entry" / "prompt.md").read_text()
    csv = text.split("```csv\n", 1)[1].split("```", 1)[0]
    bars = tc.map_bars(pd.read_csv(io.StringIO(csv)), venue="binance-futures", symbol="x", interval="1h")
    signal = bars[bars["flow_pressure"] > 20].iloc[0]
    entry = bars[bars["time"] >= signal["known_at"]].iloc[0]
    print(f"\nsignal bar {signal['time']:%H:%M} known at {signal['known_at']:%H:%M}; "
          f"entry {entry['time']:%Y-%m-%d %H:%M} at {entry['open']}")
    assert signal["time"] == pd.Timestamp("2026-07-14 15:00", tz="UTC")
    assert entry["time"] == pd.Timestamp("2026-07-14 16:00", tz="UTC") and entry["open"] == 172.40
    assert signal["open"] == 171.20 and signal["close"] == 172.50   # the two wrong answers


@pytest.mark.network
def test_live_server_lists_the_tools_skill_md_names(net):
    req = urllib.request.Request(
        "https://aperiodic.io/mcp", method="POST",
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                 "Mcp-Protocol-Version": "2025-06-18", "User-Agent": "quant-skills-tests"})
    with urllib.request.urlopen(req, timeout=60) as r:
        live = {t["name"]: t["description"] for t in json.loads(r.read())["result"]["tools"]}
    saved = {t["name"] for t in json.loads(MCP_TOOLS.read_text())["tools"]}
    print(f"\nlive MCP tools: {sorted(live)}")
    assert set(live) == saved and "valid one hour" in live["get_data"]


def test_monthly_bars_are_known_at_the_next_month():
    bars = pd.DataFrame({"time": pd.to_datetime(["2025-01-01", "2025-02-01"], utc=True),
                         "open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0], "close": [1.0, 2.0]})
    out = tc.map_bars(bars, venue="binance-futures", symbol="perpetual-BTC-USDT:USDT",
                      interval="1mo", clock="exchange")
    assert list(out["known_at"]) == list(pd.to_datetime(["2025-02-01", "2025-03-01"], utc=True))
