# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Known-answer tests for lookahead-audit (truncation_test.py, scan_lookahead.py).

Planted leaks (centred rolling mean, full-sample z-score, shift(-1), backward fill, a centred
convolution) must all fail the truncation test; trailing look-alikes must pass. The static scan
must find every planted pattern in a fixture and stay quiet on clean look-alikes.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "plugins" / "quant-foundations" / "skills" / "lookahead-audit" / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tt, sc = _load("truncation_test"), _load("scan_lookahead")


def bars(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"time": pd.date_range("2025-05-01", periods=n, freq="5min", tz="UTC"),
                         "close": 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n))),
                         "flow": rng.normal(0, 1, n).cumsum() * 0.1 + rng.normal(0, 1, n)})


FEATURES = textwrap.dedent('''
    import numpy as np, pandas as pd

    def leaky(df):
        x = df["flow"]
        return pd.DataFrame({
            "centred_mean": df["close"].rolling(21, center=True).mean(),
            "z_full": (x - x.mean()) / x.std(),
            "next_close": df["close"].shift(-1),
            "flow_bfill": x.where(df.index % 3 != 0).bfill(),
            "convolved": pd.Series(np.convolve(x, np.ones(9) / 9, mode="same"), index=df.index),
        })

    def clean(df):
        x = df["flow"]
        return pd.DataFrame({
            "z_trailing": (x - x.rolling(100).mean()) / x.rolling(100).std(),
            "z_trailing_shifted": ((x - x.rolling(100).mean()) / x.rolling(100).std()).shift(1),
            "lag1": df["close"].shift(1),
            "ewm": x.ewm(span=20).mean(),
            "expanding_mean": x.expanding().mean(),
            "ret": df["close"].pct_change(),
            "flow_ffill": x.where(df.index % 3 != 0).ffill(),
            "rank_168": x.rolling(168).rank(pct=True),
        })

    def both(df):
        return pd.concat([leaky(df), clean(df)], axis=1)
''')


@pytest.fixture()
def feats(tmp_path):
    f = tmp_path / "feats.py"
    f.write_text(FEATURES)
    return f


def test_planted_leaks_fail_and_clean_features_pass(feats):
    func = tt.load_function(f"{feats}:both")
    res = tt.truncation_test(func, bars())
    leaks = sorted(c for c, r in res["columns"].items() if r["leaks"])
    print("\n" + tt.report(res))
    assert leaks == sorted(["centred_mean", "z_full", "next_close", "flow_bfill", "convolved"])
    assert "full-sample" in res["columns"]["z_full"]["shape"]
    assert "last 10 rows" in res["columns"]["centred_mean"]["shape"]
    assert "last row before" in res["columns"]["next_close"]["shape"]


def test_cli_exit_codes_and_json(feats, tmp_path):
    data = tmp_path / "bars.parquet"
    bars().to_parquet(data)
    out = tmp_path / "res.json"
    assert tt.main(["--input", str(data), "--feature", f"{feats}:leaky", "--json", str(out)]) == 1
    assert json.loads(out.read_text())["columns"]["z_full"]["leaks"] is True
    assert tt.main(["--input", str(data), "--feature", f"{feats}:clean"]) == 0


def test_wrong_shape_and_nondeterminism_are_explained(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text("import numpy as np\n"
                 "def drops(df): return df['close'].pct_change().dropna()\n"
                 "def noisy(df): return df['close'] * np.random.rand(len(df))\n")
    with pytest.raises(SystemExit, match="one row per input row"):
        tt.truncation_test(tt.load_function(f"{f}:drops"), bars(300))
    with pytest.raises(SystemExit, match="not deterministic"):
        tt.truncation_test(tt.load_function(f"{f}:noisy"), bars(300))


def test_centred_window_shows_predictability_on_pure_noise():
    """The demo in SKILL.md: a random walk has no edge, yet a centred window 'predicts' it."""
    df = bars(20000, seed=1)
    c = df["close"]
    nxt = c.pct_change().shift(-1)
    centred = c - c.rolling(21, center=True).mean()
    trailing = c - c.rolling(21).mean()
    ic_c = spearmanr(centred, nxt, nan_policy="omit").statistic
    ic_t = spearmanr(trailing, nxt, nan_policy="omit").statistic
    print(f"\nrandom walk, 20,000 bars: next-bar rank IC of close minus its 21-bar mean: centred {ic_c:.2f}, "
          f"trailing {ic_t:.2f}")
    assert ic_c < -0.2 and abs(ic_t) < 0.03


# ---------------------------------------------------------------- static scan

PLANTED = textwrap.dedent('''
    df["f1"] = df["x"].shift(-1)
    df["f2"] = df["x"].rolling(20, center=True).mean()
    df["f3"] = df["x"].bfill()
    df["f4"] = df["x"].fillna(method="bfill")
    df["z"] = (df["x"] - df["x"].mean()) / df["x"].std()
    df["z2"] = zscore(df["x"])
    X = StandardScaler().fit_transform(features)
    hourly = df.resample("1h", label="right", closed="right").last()
    j = pd.merge_asof(bars, funding, on="time",
                      direction="nearest")
    df["bucket"] = pd.qcut(df["x"], 5, labels=False)
    df["pnl"] = df["signal"] * df["ret"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3)
    df["f5"] = df["x"].interpolate()
    df = df.fillna(df.mean())
    j2 = pd.merge_asof(bars_5m, oi_1h, on="time")
''').strip().splitlines()

CLEAN = textwrap.dedent('''
    df["c1"] = df["x"].shift(1)
    df["c2"] = df["x"].rolling(20).mean()
    df["c3"] = df["x"].rolling(20, center=False).mean()
    df["c4"] = df["x"].ffill()
    df["c5"] = (df["x"] - df["x"].rolling(100).mean()) / df["x"].rolling(100).std()
    df["c6"] = df["x"].expanding().mean()
    hourly = df.resample("1h", label="left", closed="left").last()
    j = pd.merge_asof(bars, quotes, left_on="known_at", right_on="ts_recv", direction="backward")
    pnl = df["position"].shift(1) * df["ret"]
    scaler = StandardScaler().fit(X_train)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, shuffle=False)
    df["fwd_ret"] = df["close"].shift(-12) / df["close"] - 1
    cv = KFold(n_splits=5, shuffle=False)
    df["c7"] = df["x"].fillna(0)
    pnl = pos * fwd_ret
''').strip().splitlines()


def test_static_scan_recall_and_precision():
    hits = {f["line"] for f in sc.scan_code("\n".join(PLANTED), "planted.py") if f["severity"] in ("leak", "check")}
    # the merge_asof on lines 9-10 is one planted leak reported on its first line
    planted_lines = [i for i in range(1, len(PLANTED) + 1) if i != 10]
    recall = sum(i in hits for i in planted_lines)
    false_pos = [f for f in sc.scan_code("\n".join(CLEAN), "clean.py") if f["severity"] in ("leak", "check")]
    print(f"\nstatic scan: {recall} of {len(planted_lines)} planted leaks found; {len(false_pos)} findings on "
          f"{len(CLEAN)} clean look-alikes")
    assert recall == len(planted_lines)
    assert len(false_pos) <= 1, false_pos
    labels = [f for f in sc.scan_code("\n".join(CLEAN), "clean.py") if f["severity"] == "label"]
    assert len(labels) == 1 and "fwd_ret" in labels[0]["code"]


def test_scan_reads_notebooks_and_ignores_comments(tmp_path):
    nb = {"cells": [{"cell_type": "markdown", "source": ["x.shift(-1) in prose"]},
                    {"cell_type": "code", "source": ["# df['a'] = x.shift(-1)\n", "df['b'] = x.rolling(5, center=True).mean()\n"]}],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    p = tmp_path / "nb.ipynb"
    p.write_text(json.dumps(nb))
    assert sc.main([str(p)]) == 1
    found = sc.scan_code(sc.read_code(p), str(p))
    assert [f["rule"] for f in found] == ["centred-window"]


# ---------------------------------------------------------------- the eval cases' known answers

EVALS = ROOT / "plugins" / "quant-foundations" / "evals"


def test_eval_centred_filter_only_flow_smooth_leaks(tmp_path):
    prompt = (EVALS / "lookahead-audit--centred-filter" / "prompt.md").read_text()
    module = prompt.split("```python\n")[1].split("```")[0]
    (tmp_path / "features.py").write_text(module)
    rng = np.random.default_rng(5)
    n = 3000
    df = pd.DataFrame({"time": pd.date_range("2025-03-01", periods=n, freq="1h", tz="UTC"),
                       "close": 60000 * np.exp(np.cumsum(rng.normal(0, 4e-3, n))),
                       "flow": rng.normal(0, 1, n)})
    res = tt.truncation_test(tt.load_function(f"{tmp_path / 'features.py'}:make_features"), df)
    assert [c for c, r in res["columns"].items() if r["leaks"]] == ["flow_smooth"]
    found = sc.scan_code(module, "features.py")  # the scan names np.convolve(mode="same") too
    assert [(f["rule"], f["severity"]) for f in found] == [("centred-filter", "leak")]
    assert "mode=\"same\"" in found[0]["code"]


def test_eval_zscore_data_full_sample_inflates_sharpe():
    df = pd.read_csv(EVALS / "lookahead-audit--zscore-backtest" / "data" / "perp_1h_flow.csv")
    r, x = df["close"].pct_change(), df["flow"]

    def sharpe(z):
        pos = pd.Series(np.where(z > 1, 1, np.where(z < -1, -1, 0)), index=df.index)
        pnl = (pos.shift(1) * r).dropna()
        return pnl.mean() / pnl.std() * np.sqrt(8760)
    full = sharpe((x - x.mean()) / x.std())
    trail = sharpe((x - x.rolling(168).mean()) / x.rolling(168).std())
    print(f"\nz-score eval data: Sharpe with full-sample z {full:.1f}, with 168-hour trailing z {trail:.1f}")
    assert full > trail + 5


# ---------------------------------------------------------------- regressions: scan false negatives

MISSED = textwrap.dedent('''
    a = df["x"].shift(-h)
    b = df["x"].shift(periods = -horizon)
    c = df["x"].diff(-1)
    d = df["x"].pct_change(periods=-12)
    e = np.roll(x, -1)
    f = df["x"].reindex(idx, method="nearest")
    g = df["x"] / df["x"].abs().max()
    h = close / close.iloc[-1]
    i = x.sub(x.mean()).div(x.std())
    j = (x - np.mean(x)) / np.std(x)
    k = df["x"].rank(pct=True)
    l = pd.cut(df["x"], 10)
    m = px.merge(flow[["time", "f"]], left_on="ts", right_on="time", how="left")
    n = df.merge(oi, on=["asset", "time"])
    o = pd.merge_asof(df.sort_values("time"), oi.sort_values("time"), on="time")
    p = pd.merge_asof(a.sort_values("t"), b.sort_values("t"), on="t",
                      direction="forward")
    q = pd.Series(np.convolve(x, w, mode="same"))
    r = filtfilt(b_, a_, x)
    s = savgol_filter(x, 11, 3)
    t = gaussian_filter1d(x, 3)
    u = df["x"] - df["x"].mean()
''').strip().splitlines()

LOOKALIKES = textwrap.dedent('''
    a = x.expanding().rank(pct=True)
    b = df.groupby("time")["x"].rank(pct=True)
    c = x.rolling(168).rank(pct=True)
    d = pd.cut(df["x"], [-np.inf, -1, 1, np.inf])
    e = pd.merge_asof(bars.sort_values("known_at"), oi.sort_values("known_at"), on="known_at")
    f = train_test_split(X, y, test_size=len(X) // 5, shuffle=False)
    g = np.roll(x, 1)
    h = df["x"].diff(1) / df["x"].shift(1)
    i = df["x"] / df["x"].rolling(20).std()
    j = lfilter([1.0], [1.0, -0.9], x)
''').strip().splitlines()


def test_scan_finds_variants_it_used_to_miss():
    """Each line is a leak the scan missed: a variable shift, diff/pct_change(-k), np.roll, nearest
    fill, scaling by the whole-sample max or last value, full-column rank, pd.cut with a bin count,
    left_on/on=[...] joins, nested parentheses in merge_asof, and the named centred filters."""
    found = sc.scan_code("\n".join(MISSED), "missed.py")
    hits = {f["line"] for f in found if f["severity"] in ("leak", "check")}
    missed = [MISSED[i - 1] for i in range(1, len(MISSED) + 1) if i not in hits and i != 17]
    assert not missed, missed
    sev = {f["line"]: f["severity"] for f in found}
    assert sev[7] == "leak" and sev[15] == "check" and sev[16] == "leak"  # max-scaling; merge_asof
    assert not [f for f in sc.scan_code("\n".join(LOOKALIKES), "ok.py")], "false alarms on look-alikes"


def test_truncation_accepts_a_time_index_and_rejects_unsorted(tmp_path):
    f = tmp_path / "f.py"
    f.write_text("def by_time(df):\n"
                 "    d = df.set_index('time')\n"
                 "    return (d['close'] - d['close'].rolling(21, center=True).mean()).rename('c')\n")
    res = tt.truncation_test(tt.load_function(f"{f}:by_time"), bars(500))
    assert res["columns"]["c"]["leaks"] is True
    with pytest.raises(SystemExit, match="not sorted"):
        tt.truncation_test(tt.load_function(f"{f}:by_time"), bars(500).iloc[::-1])


def test_a_label_keyed_by_an_f_string_is_a_label_not_a_leak():
    found = sc.scan_code('out[f"fwd_{h}"] = lp.shift(-(lag + h)) - lp.shift(-lag)\n', "x.py")
    assert [f["severity"] for f in found] == ["label"]
    found = sc.scan_code('df[f"feat_{h}"] = lp.shift(-h)\n', "x.py")
    assert [f["severity"] for f in found] == ["leak"]


# ---------------------------------------------------------------- regressions (review 2)

def _panel(n_times=400, assets="ABCD", seed=1):
    times = pd.date_range("2025-01-01", periods=n_times, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"time": np.repeat(times, len(assets)), "asset": np.tile(list(assets), n_times),
                         "x": rng.normal(size=n_times * len(assets))})


PANEL_FEATURES = textwrap.dedent('''
    import pandas as pd

    def make(df):
        g = df.groupby("asset")["x"]
        return pd.DataFrame({
            "xs_rank": df.groupby("time")["x"].rank(pct=True),
            "xs_demean": df["x"] - df.groupby("time")["x"].transform("mean"),
            "lag_x": g.shift(1),
            "roll_24": g.transform(lambda s: s.rolling(24).mean()),
            "z_full_asset": (df["x"] - g.transform("mean")) / g.transform("std"),
            "next_x": g.shift(-1),
        }, index=df.index)
''')


def test_panel_cross_sections_are_not_leaks(tmp_path):
    """A cut inside a timestamp changed every cross-sectional rank and demeaning of that time:
    both were reported as LEAK. Cuts now fall between timestamps; per-asset leaks still fail."""
    f = tmp_path / "pf.py"
    f.write_text(PANEL_FEATURES)
    res = tt.truncation_test(tt.load_function(f"{f}:make"), _panel())
    leaks = sorted(c for c, r in res["columns"].items() if r["leaks"])
    print("\npanel, 400 times x 4 assets: leaks", leaks)
    assert leaks == ["next_x", "z_full_asset"]
    # the CLI reads the panel with --key, and says so when it is missing
    _panel().sample(frac=1.0, random_state=0).sort_values(["asset", "time"]).to_csv(tmp_path / "p.csv", index=False)
    assert tt.main(["--input", str(tmp_path / "p.csv"), "--feature", f"{f}:make", "--key", "asset"]) == 1
    with pytest.raises(SystemExit, match="--key asset"):
        tt.main(["--input", str(tmp_path / "p.csv"), "--feature", f"{f}:make"])


def test_non_numeric_features_are_compared_not_dropped(tmp_path):
    """Category and string columns were dropped before the comparison: a pd.qcut label leaked
    and the report said 'no look-ahead found'."""
    f = tmp_path / "cat.py"
    f.write_text("import numpy as np, pandas as pd\n"
                 "def make(df):\n"
                 "    x = df['flow']\n"
                 "    return pd.DataFrame({'bucket': pd.qcut(x, 5),\n"
                 "                         'side': np.where(x > x.median(), 'long', 'short'),\n"
                 "                         'side_trailing': np.where(x > x.rolling(50).median(), 'long', 'short'),\n"
                 "                         'bucket_fixed': pd.cut(x, [-np.inf, -1, 1, np.inf])}, index=df.index)\n")
    res = tt.truncation_test(tt.load_function(f"{f}:make"), bars(1000))
    leaks = sorted(c for c, r in res["columns"].items() if r["leaks"])
    assert leaks == ["bucket", "side"], leaks
    assert res["columns"]["bucket"]["max_abs_diff"] is None and "not numeric" in tt.report(res)


def test_polars_feature_functions(tmp_path):
    pytest.importorskip("polars")
    f = tmp_path / "plf.py"
    f.write_text("import polars as pl\n"
                 "def make(df):\n"
                 "    return df.select((pl.col('flow') - pl.col('flow').rolling_mean(24)).alias('trail'),\n"
                 "                     ((pl.col('flow') - pl.col('flow').mean()) / pl.col('flow').std()).alias('z_full'),\n"
                 "                     pl.col('close').shift(-1).alias('next_close'))\n")
    res = tt.truncation_test(tt.load_function(f"{f}:make"), bars(800), polars=True)
    assert {c: r["leaks"] for c, r in res["columns"].items()} == {"trail": False, "z_full": True, "next_close": True}


REALISTIC_CLEAN = textwrap.dedent('''
    df["ret"] = df["close"].pct_change()
    df["position"] = df["signal"].shift(1)
    df["pnl"] = df["position"] * df["ret"]
    pos = sig.shift(1)
    pnl = pos * ret
    df = df.with_columns(pl.col("signal").shift(1).alias("position"))
    df = df.with_columns((pl.col("position") * pl.col("ret")).alias("pnl"))
    strat = df["pos"].shift(1) * df["close"].pct_change()
    out = df.with_columns(pl.col("x").rank().over("time").alias("xs_rank"))
    out = df.with_columns(((pl.col("x") - pl.col("x").rolling_mean(100)) / pl.col("x").rolling_std(100)).alias("z"))
    xs = w.sub(w.mean(axis=1), axis=0)
    scaler.fit(X_train)
''').strip().splitlines()

REALISTIC_LEAKY = textwrap.dedent('''
    df["pnl"] = df["signal"] * df["close"].pct_change()
    df["pnl2"] = df["pos"].mul(df["ret"])
    out = df.with_columns(pl.col("x").shift(n=-1).alias("f"))
    out = df.with_columns(((pl.col("x") - pl.col("x").mean()) / pl.col("x").std()).alias("z"))
    out = df.with_columns(pl.col("x").fill_null(strategy="backward"))
    out = df.with_columns(pl.col("x").backward_fill())
    j = bars.join_asof(oi, on="known_at", strategy="forward")
    h = df.group_by_dynamic("time", every="1h", label="right").agg(pl.col("x").last())
    X = scaler.fit_transform(X)
    trend, cycle = sm.tsa.filters.hpfilter(df["close"], lamb=1600)
    df["smooth"] = lowess(df["x"], df.index, frac=0.1)[:, 1]
''').strip().splitlines()


def test_scan_realistic_pandas_and_polars():
    """The correct lagged-position pattern was a 'leak'; polars variants, pct_change() returns,
    .mul(), scaler instances and two-sided macro filters were missed."""
    fp = [f for f in sc.scan_code("\n".join(REALISTIC_CLEAN), "ok.py") if f["severity"] in ("leak", "check")]
    hits = {f["line"] for f in sc.scan_code("\n".join(REALISTIC_LEAKY), "bad.py") if f["severity"] in ("leak", "check")}
    missed = [REALISTIC_LEAKY[i - 1] for i in range(1, len(REALISTIC_LEAKY) + 1) if i not in hits]
    print(f"\nrealistic code: {len(REALISTIC_LEAKY) - len(missed)} of {len(REALISTIC_LEAKY)} leaks found, "
          f"{len(fp)} findings on {len(REALISTIC_CLEAN)} clean lines")
    assert not fp, fp
    assert not missed, missed
