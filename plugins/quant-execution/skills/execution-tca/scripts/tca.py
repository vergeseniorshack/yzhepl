#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Transaction cost analysis: implementation shortfall per parent order and in aggregate.

Sign convention: s = +1 for a buy, -1 for a sell; every cost is s * (paid - benchmark), so a
POSITIVE number is always a cost, for buys and sells alike. Fees: positive = paid, negative = rebate.

Decomposition (Perold 1988, expanded with a delay term as in Kissell 2013), in quote currency, for a
parent order of X with fills x_i at p_i (Q = sum x_i), decision mid P_d, arrival mid P_a, end mid P_e:

  delay        = s * X * (P_a - P_d)               waiting between decision and arrival
  execution    = s * sum x_i (p_i - P_a)           impact + timing while working the order
     at_fill   = s * sum x_i (p_i - mid_i)         spread + immediate impact; mid_i = mid just before fill i
     drift     = s * sum x_i (mid_i - P_a)         market move and permanent impact during the order
  opportunity  = s * (X - Q) * (P_e - P_a)         the part never filled, marked at the end
  fees         = sum of fees
  total        = delay + execution + opportunity + fees  (exactly), in bps of X * P_d

Aggregate across orders by notional: sum(total) / sum(X * P_d). The simple mean of per-order bps
is printed only to show how far it is from the notional-weighted figure.

Examples
  python3 tca.py analyse --fills fills.csv --orders orders.csv --quotes quotes.parquet
  python3 tca.py analyse --fills fills.csv --orders orders.csv --input bars.parquet --interval 1m
  python3 tca.py analyse --demo --source aperiodic --sample btc-5m     # simulated TWAP, free sample
  python3 tca.py pretrade --qty 50 --adv 200000 --daily-vol 0.03 --spread-bps 0.2

Research only: reads files, prints a report, writes JSON with --json. Places no orders.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import qsio

COMPONENTS = ["delay", "execution", "opportunity", "fees"]


# ----------------------------------------------------------------------------- loading
def parse_time(s: pd.Series, allow_missing: bool = False) -> pd.Series:
    """UTC timestamps from datetimes, ISO strings or epochs (unit guessed by size; fractional
    float epochs keep their fraction). Missing values are an error unless allow_missing."""
    if not allow_missing and s.isna().any():
        raise SystemExit(f"'{s.name}' has {int(s.isna().sum())} missing timestamps; fill or drop those rows")
    if s.isna().all():
        return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        mx = float(np.nanmax(np.abs(s.to_numpy(dtype="float64"))))
        unit = "ns" if mx > 1e17 else "us" if mx > 1e14 else "ms" if mx > 1e11 else "s"
        v = s.astype("int64") if pd.api.types.is_integer_dtype(s) else s.astype("float64")
        return pd.to_datetime(v, unit=unit, utc=True).dt.as_unit("ns")
    return pd.to_datetime(s, utc=True).dt.as_unit("ns")


def side_sign(v) -> np.ndarray:
    s = pd.Series(v).astype(str).str.strip().str.lower()
    out = np.where(s.isin(["buy", "b", "1", "+1", "1.0", "long"]), 1.0,
                   np.where(s.isin(["sell", "s", "-1", "-1.0", "short"]), -1.0, np.nan))
    if np.isnan(out).any():
        raise SystemExit(f"side values {sorted(set(s[np.isnan(out)]))} are not buy/sell")
    return out


def _col(df: pd.DataFrame, names: list[str], what: str, required: bool = True):
    for n in names:
        if n in df.columns:
            return n
    if required:
        raise SystemExit(f"no {what} column; expected one of {names} (have {list(df.columns)})")
    return None


def load_fills(path) -> pd.DataFrame:
    f = qsio.load_table(path, time_col=None)
    tcol = _col(f, ["ts_fill", "ts", "time", "timestamp"], "fill time")
    out = pd.DataFrame({
        "ts": parse_time(f[tcol]),
        "order_id": f[_col(f, ["order_id", "parent_id"], "order_id")].astype(str),
        "qty": f[_col(f, ["qty", "quantity", "size"], "fill quantity")].astype("float64").abs(),
        "price": f[_col(f, ["price", "fill_price", "px"], "fill price")].astype("float64"),
    })
    if out[["qty", "price"]].isna().any().any() or (out["price"] <= 0).any():
        raise SystemExit("fills: missing quantity or price, or a price <= 0; fix or drop those rows")
    fee = _col(f, ["fee", "fees", "commission"], "fee", required=False)
    out["fee"] = f[fee].astype("float64").fillna(0.0) if fee else 0.0
    side = _col(f, ["side"], "side", required=False)
    if side:
        out["side"] = side_sign(f[side])
    return out


def load_orders(path) -> pd.DataFrame:
    o = qsio.load_table(path, time_col=None)
    out = pd.DataFrame({
        "order_id": o[_col(o, ["order_id", "parent_id"], "order_id")].astype(str),
        "side": side_sign(o[_col(o, ["side"], "side")]),
        "target_qty": o[_col(o, ["target_qty", "qty", "quantity"], "target_qty")].astype("float64").abs(),
        "arrival_ts": parse_time(o[_col(o, ["arrival_ts"], "arrival_ts")]),
    })
    d = _col(o, ["decision_ts"], "decision_ts", required=False)
    out["decision_ts"] = (parse_time(o[d], allow_missing=True).fillna(out["arrival_ts"]) if d
                          else out["arrival_ts"])
    e = _col(o, ["end_ts"], "end_ts", required=False)
    out["end_ts"] = parse_time(o[e], allow_missing=True) if e else pd.NaT
    if out.order_id.duplicated().any():
        raise SystemExit("orders: duplicated order_id")
    if not (out.target_qty > 0).all():
        raise SystemExit("orders: target_qty must be > 0 (it is the paper portfolio the cost is measured on)")
    if (out.decision_ts > out.arrival_ts).any():
        raise SystemExit("orders: decision_ts after arrival_ts; check the clocks")
    return out


class Market:
    """Mid prices at any time by backward as-of join, plus optional VWAP sources.

    quotes: event level (ts, bid_px, ask_px): mid at T = last quote at or before T.
    bars:   left-labelled (time, mid/close, optional vwap and volume): a bar's values are known at
            time + interval, so the mid at T is the last bar with known_at <= T."""

    def __init__(self, quotes: pd.DataFrame | None = None, bars: pd.DataFrame | None = None,
                 interval: str | None = None, trades: pd.DataFrame | None = None):
        self.trades = None
        if trades is not None:          # market prints (_ts, _p, _q), sorted once for the windows
            tr = trades.dropna(subset=["_ts", "_p", "_q"]).sort_values("_ts", kind="stable")
            self._tr_t = pd.DatetimeIndex(pd.to_datetime(tr["_ts"], utc=True)).as_unit("ns").asi8
            self._tr_p, self._tr_q = tr["_p"].to_numpy(dtype="float64"), tr["_q"].to_numpy(dtype="float64")
            self.trades = tr
        self.bars = None
        self.stale_ns = None            # bars: a mid older than one bar means the bar is missing
        if quotes is not None:
            q = quotes
            t = _col(q, ["ts_recv", "ts_event", "ts", "time", "exchange_timestamp"], "quote time")
            b = _col(q, ["bid_px", "bid_price"], "bid")
            a = _col(q, ["ask_px", "ask_price"], "ask")
            bid, ask = q[b].astype("float64"), q[a].astype("float64")
            bad = (bid.isna() | ask.isna() | (bid <= 0) | (bid > ask)).to_numpy()
            if bad.any():
                print(f"note: dropped {int(bad.sum())} quotes with a missing or non-positive side or "
                      "bid > ask", file=sys.stderr)
            self.t = pd.DatetimeIndex(parse_time(q[t])).asi8[~bad]
            self.mid = ((bid + ask) / 2).to_numpy(dtype="float64")[~bad]
            if len(self.t) == 0:
                raise SystemExit("quotes: no usable quote (every row has a missing side or bid > ask)")
            if (np.diff(self.t) < 0).any():
                raise SystemExit(f"quotes: '{t}' is not sorted ascending; sort the quotes by time "
                                 "(the as-of join needs it) and check why they were out of order")
            self.kind = (f"quotes ('{t}' clock; mid at or before each time; the prevailing mid "
                         "strictly before each fill)")
        elif bars is not None:
            if interval is None:
                raise SystemExit("bars need --interval (e.g. 1m, 5m)")
            bb = qsio.add_known_at(bars, interval)
            m = _col(bb, ["mid", "midprice", "close"], "mid or close")
            known = pd.DatetimeIndex(parse_time(bb["known_at"])).asi8
            if (np.diff(known) < 0).any():
                raise SystemExit("bars: 'time' is not sorted ascending; sort the bars by time")
            mid = bb[m].to_numpy(dtype="float64")
            ok = np.isfinite(mid) & (mid > 0)
            if not ok.all():
                print(f"note: {int((~ok).sum())} bars have no usable {m}; the mid at those times is "
                      "the last bar that has one", file=sys.stderr)
            self.t, self.mid = known[ok], mid[ok]
            if len(self.t) == 0:
                raise SystemExit(f"bars: no usable '{m}' value")
            self._bar_open = pd.DatetimeIndex(parse_time(bb["time"])).asi8
            self._bar_known = known
            self.bars = bb
            self.interval = interval
            self.stale_ns = int(pd.Timedelta(qsio.interval_timedelta(interval)).value)
            self.kind = f"bars ({m} known at bar close, {interval})"
        else:
            raise SystemExit("give market data: --quotes, or --input bars with --interval, "
                             "or --source aperiodic")

    def mid_at(self, ts, strict: bool = False, with_age: bool = False):
        """Last mid at or before each time; strict=True: strictly before (quotes only: a quote
        stamped with a fill's own timestamp may already show that fill's impact). with_age: also
        how old that mid is at each time, in nanoseconds."""
        q = pd.DatetimeIndex(pd.to_datetime(ts, utc=True)).as_unit("ns").asi8
        side = "left" if strict and self.bars is None else "right"
        i = np.searchsorted(self.t, q, side=side) - 1
        mid = np.where(i >= 0, self.mid[np.clip(i, 0, None)], np.nan)
        if with_age:
            return mid, np.where(i >= 0, q - self.t[np.clip(i, 0, None)], np.iinfo(np.int64).max)
        return mid

    def interval_vwap(self, start, end, closed_end: bool = False) -> tuple[float, float, str]:
        """VWAP and market volume over [start, end) ([start, end] with closed_end, used when the
        window ends at the last fill, so that fill's own print is in it). Trades if given (exact),
        else whole bars inside. Binary search on sorted times: linear in the window, not the tape."""
        t0, t1 = pd.Timestamp(start).as_unit("ns").value, pd.Timestamp(end).as_unit("ns").value
        if self.trades is not None:
            lo = np.searchsorted(self._tr_t, t0, side="left")
            hi = np.searchsorted(self._tr_t, t1, side="right" if closed_end else "left")
            p, q = self._tr_p[lo:hi], self._tr_q[lo:hi]
            v = float(q.sum())
            return (float((p * q).sum() / v) if v > 0 else np.nan, v,
                    "trades in [arrival, end" + ("]" if closed_end else ")"))
        if self.bars is not None and {"vwap", "volume"} <= set(self.bars.columns):
            lo = np.searchsorted(self._bar_open, t0, side="left")
            hi = np.searchsorted(self._bar_known, t1, side="right")
            vw = self.bars["vwap"].to_numpy(dtype="float64")[lo:hi]
            vol = self.bars["volume"].to_numpy(dtype="float64")[lo:hi]
            use = np.isfinite(vw) & np.isfinite(vol)
            v = float(vol[use].sum())
            return (float((vw[use] * vol[use]).sum() / v) if v > 0 else np.nan, v,
                    "whole bars inside [arrival, end)")
        return np.nan, np.nan, "none (give --trades or bars with vwap and volume)"

    def twap(self, start, end) -> float:
        grid = pd.date_range(start, end, periods=61)
        return float(np.nanmean(self.mid_at(grid)))


# ----------------------------------------------------------------------------- the math
def shortfall(orders: pd.DataFrame, fills: pd.DataFrame, mkt: Market) -> pd.DataFrame:
    """One row per parent order: IS in currency and bps of decision notional, decomposed."""
    fills = fills.copy()
    fills["mid_fill"] = mkt.mid_at(fills["ts"], strict=True)
    orphan = ~fills["order_id"].isin(orders["order_id"])
    if orphan.any():
        print(f"note: {int(orphan.sum())} fills belong to no parent order and are ignored: order_id "
              f"{sorted(fills.loc[orphan, 'order_id'].unique())[:10]}", file=sys.stderr)
    # group once: a mask over every fill per order was O(orders x fills), 7 s for 2,000 orders
    # and 200,000 fills
    by_order = fills.groupby("order_id", sort=False).indices
    empty = fills.iloc[:0]
    rows, stale, beyond = [], [], []
    for o in orders.itertuples(index=False):
        idx = by_order.get(o.order_id)
        f = fills.iloc[idx] if idx is not None else empty
        s, X = o.side, o.target_qty
        if "side" in f.columns and len(f) and (f["side"] != s).any():
            raise SystemExit(f"order {o.order_id}: fills on the other side of the parent order")
        if len(f) and (f["ts"] < o.arrival_ts).any():
            raise SystemExit(f"order {o.order_id}: fills before arrival_ts; check the clocks")
        if pd.notna(o.end_ts) and len(f) and (f["ts"] > o.end_ts).any():
            raise SystemExit(f"order {o.order_id}: fills after end_ts; check the clocks or end_ts")
        if pd.notna(o.end_ts) and o.end_ts < o.arrival_ts:
            raise SystemExit(f"order {o.order_id}: end_ts before arrival_ts; check the clocks")
        if pd.isna(o.end_ts) and f["qty"].sum() < X * (1 - 1e-9):
            print(f"note: order {o.order_id} is partly filled and has no end_ts: the unfilled part is "
                  "marked at the last fill (or arrival), which understates opportunity cost; give end_ts",
                  file=sys.stderr)
        end = o.end_ts if pd.notna(o.end_ts) else (f["ts"].max() if len(f) else o.arrival_ts)
        mids, age = mkt.mid_at([o.decision_ts, o.arrival_ts, end], with_age=True)
        Pd, Pa, Pe = (float(v) for v in mids)
        if mkt.stale_ns is not None:
            stale += [f"{o.order_id} {k}" for k, v, a in zip(("decision", "arrival", "end"), mids, age)
                      if v == v and a >= mkt.stale_ns]
        elif pd.Timestamp(end).as_unit("ns").value > mkt.t[-1]:
            beyond.append(str(o.order_id))
        Q = float(f["qty"].sum())
        if Q > X * (1 + 1e-9):
            print(f"note: order {o.order_id} filled {Q} > target {X}; opportunity cost set by X - Q < 0",
                  file=sys.stderr)
        px_q = float((f["qty"] * f["price"]).sum())
        has_all_mids = not len(f) or bool(f["mid_fill"].notna().all())
        mid_q = float((f["qty"] * f["mid_fill"]).sum()) if has_all_mids else float("nan")
        r = {"order_id": o.order_id, "side": "buy" if s > 0 else "sell", "target_qty": X,
             "filled_qty": Q, "fill_rate": Q / X if X else np.nan,
             "avg_px": px_q / Q if Q else np.nan, "decision_mid": Pd, "arrival_mid": Pa,
             "end_mid": Pe, "end_ts": str(end), "paper_notional": X * Pd,
             "arrival_mid_age_s": float(age[1]) / 1e9 if age[1] < np.iinfo(np.int64).max else np.nan}
        r["delay"] = s * X * (Pa - Pd)
        r["execution"] = s * (px_q - Q * Pa)
        r["at_fill"] = s * (px_q - mid_q) if has_all_mids else float("nan")
        r["drift"] = s * (mid_q - Q * Pa) if has_all_mids else float("nan")
        r["opportunity"] = s * (X - Q) * (Pe - Pa)
        r["fees"] = float(f["fee"].sum())
        r["total"] = r["delay"] + r["execution"] + r["opportunity"] + r["fees"]
        # the same total split as Wagner and Glass / Kissell: delay on the filled quantity only,
        # the unfilled part marked from the decision mid
        r["delay_on_filled"] = s * Q * (Pa - Pd)
        r["opportunity_from_decision"] = s * (X - Q) * (Pe - Pd)
        for k in COMPONENTS + ["at_fill", "drift", "total", "delay_on_filled", "opportunity_from_decision"]:
            r[k] += 0.0                                   # -0.0 (a sell's zero) prints as 0.00
            r[f"{k}_bps"] = r[k] / r["paper_notional"] * 1e4
        vw, vol, how = mkt.interval_vwap(o.arrival_ts, end, closed_end=pd.isna(o.end_ts))
        r["vwap"], r["market_volume"], r["vwap_source"] = vw, vol, how
        r["participation"] = Q / vol if vol and vol > 0 else np.nan
        r["vs_arrival_bps"] = s * (r["avg_px"] - Pa) / Pa * 1e4 if Q else np.nan
        r["vs_vwap_bps"] = s * (r["avg_px"] - vw) / vw * 1e4 if Q and vw == vw else np.nan
        tw = mkt.twap(o.arrival_ts, end) if end > o.arrival_ts else np.nan
        r["twap"] = tw
        r["vs_twap_bps"] = s * (r["avg_px"] - tw) / tw * 1e4 if Q and tw == tw else np.nan
        r["vs_close_bps"] = s * (r["avg_px"] - Pe) / Pe * 1e4 if Q else np.nan
        rows.append(r)
    if not rows:
        raise SystemExit("no parent orders to analyse")
    out = pd.DataFrame(rows)
    if stale:
        print(f"note: {len(stale)} benchmark mids come from a bar that closed a whole bar or more "
              f"before the time ({', '.join(stale[:6])}{' ...' if len(stale) > 6 else ''}): the bar "
              "in between is missing from the data, so those benchmarks are stale", file=sys.stderr)
    if beyond:
        print(f"note: orders {beyond[:10]} end after the last quote in the data "
              f"({pd.Timestamp(mkt.t[-1], tz='UTC'):%Y-%m-%d %H:%M:%S} UTC): their end mid, and so the "
              "opportunity cost, is the last quote's; extend the quotes to cover end_ts", file=sys.stderr)
    nomid = int(fills.loc[~orphan, "mid_fill"].isna().sum())
    if nomid:
        print(f"note: {nomid} fills have no mid strictly before them, so their at-fill / drift "
              "split is n/a (the execution total is unaffected)", file=sys.stderr)
    if out[["decision_mid", "arrival_mid"]].isna().any().any():
        bad = out.loc[out[["decision_mid", "arrival_mid"]].isna().any(axis=1), "order_id"].tolist()
        raise SystemExit(f"no market mid at or before decision/arrival for orders {bad}; "
                         "market data must start before the first decision")
    return out


def aggregate(per: pd.DataFrame) -> dict:
    """Notional-weighted (the desk's cost) and, for contrast, the unweighted mean of bps."""
    def wavg(d):
        res = {}
        for k in COMPONENTS + ["at_fill", "drift", "total", "delay_on_filled", "opportunity_from_decision"]:
            m = d[k].notna()
            n = d.loc[m, "paper_notional"].sum()
            res[k] = float(d.loc[m, k].sum() / n * 1e4) if n > 0 else float("nan")
        return res
    out = {"orders": int(len(per)), "paper_notional": float(per["paper_notional"].sum()),
           "notional_weighted_bps": wavg(per),
           "simple_mean_total_bps": float(per["total_bps"].mean()),
           "median_total_bps": float(per["total_bps"].median()),
           "p90_total_bps": float(per["total_bps"].quantile(0.9)),
           "total_cost": float(per["total"].sum())}
    for side in ("buy", "sell"):
        d = per[per.side == side]
        if len(d):
            out[f"{side}_notional_weighted_total_bps"] = wavg(d)["total"]
    return out


def sqrt_law_bps(qty, adv, daily_vol, spread_bps, y=1.0, delta=0.5) -> float:
    """Pre-trade cost in bps: half spread + Y * sigma_daily * (Q / ADV)^delta (square-root law)."""
    return float(spread_bps / 2 + y * daily_vol * (qty / adv) ** delta * 1e4)


def fit_impact(q_over_adv, daily_vol, cost_bps) -> dict:
    """Fit cost_bps = Y * sigma * (Q/ADV)^delta * 1e4 by nonlinear least squares on raw costs
    (keeps the negative costs that a log-log fit would have to drop)."""
    from scipy.optimize import curve_fit
    x = np.asarray(q_over_adv, float)
    sig = np.asarray(daily_vol, float)
    y = np.asarray(cost_bps, float)
    (Y, d), cov = curve_fit(lambda X, Y, d: Y * X[1] * X[0] ** d * 1e4, (x, sig), y, p0=(1.0, 0.5))
    se = np.sqrt(np.diag(cov))
    return {"Y": float(Y), "delta": float(d), "Y_se": float(se[0]), "delta_se": float(se[1]), "n": int(len(y))}


# ----------------------------------------------------------------------------- demo (free sample)
def demo_files(bars: pd.DataFrame, outdir: Path, fee_bps: float = 2.0,
               interval: str = "5m") -> tuple[Path, Path]:
    """A simulated 6-bar TWAP buy of 6 units and a sell of 6 units that fills 5 of 6 slices:
    each child crosses the spread at a bar close (buys at the ask, sells at the bid of the
    bar-end book). Simulated: not a real execution."""
    b = bars.reset_index(drop=True)
    step = pd.Timedelta(qsio.interval_timedelta(interval))
    i0 = int(len(b) * 0.4)
    fills, orders = [], []
    for k, (oid, side, start, nfill) in enumerate([("D1", "buy", i0, 6), ("D2", "sell", i0 + 12, 5)]):
        arr = b.loc[start, "time"]
        orders.append({"order_id": oid, "side": side, "target_qty": 6.0,
                       "decision_ts": arr - pd.Timedelta(minutes=2), "arrival_ts": arr,
                       "end_ts": arr + 6 * step})
        for j in range(nfill):
            row = b.loc[start + j]
            px = row["ask_price"] if side == "buy" else row["bid_price"]
            fills.append({"ts_fill": row["time"] + step,
                          "order_id": oid, "side": side, "qty": 1.0, "price": float(px),
                          "fee": float(px) * 1.0 * fee_bps / 1e4})
    fp, op = outdir / "demo_fills.csv", outdir / "demo_orders.csv"
    pd.DataFrame(fills).to_csv(fp, index=False)
    pd.DataFrame(orders).to_csv(op, index=False)
    return fp, op


def aperiodic_bars(sample: str) -> pd.DataFrame:
    l1 = qsio.fetch_aperiodic("l1_price", sample=sample)
    vw = qsio.fetch_aperiodic("vwap", sample=sample)
    oh = qsio.fetch_aperiodic("ohlcv", sample=sample)
    return (l1[["time", "midprice", "bid_price", "ask_price"]]
            .merge(vw[["time", "vwap"]], on="time").merge(oh[["time", "volume"]], on="time"))


# ----------------------------------------------------------------------------- report
def render(per: pd.DataFrame, agg: dict, mkt_kind: str, prov: str) -> str:
    w = agg["notional_weighted_bps"]
    lines = ["# Implementation shortfall", "",
             f"Market data: {prov}; mids from {mkt_kind}.",
             "Sign: positive = cost, for buys and sells. bps of decision notional (target x decision mid).", "",
             "| order | side | filled | IS bps | delay | execution (at fill + drift) | opportunity | fees | vs VWAP | particip. |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    def f(x, fmt):
        return "n/a" if x != x else format(x, fmt)
    for r in per.itertuples():
        lines.append(f"| {r.order_id} | {r.side} | {r.filled_qty:g}/{r.target_qty:g} | {r.total_bps:.2f} | "
                     f"{r.delay_bps:.2f} | {r.execution_bps:.2f} ({f(r.at_fill_bps, '.2f')} + {f(r.drift_bps, '.2f')}) | "
                     f"{r.opportunity_bps:.2f} | {r.fees_bps:.2f} | {f(r.vs_vwap_bps, '.2f')} | "
                     f"{f(r.participation, '.1%')} |")
    lines += ["",
              f"**Notional-weighted IS: {w['total']:.2f} bps** = delay {w['delay']:.2f} + execution "
              f"{w['execution']:.2f} + opportunity {w['opportunity']:.2f} + fees {w['fees']:.2f} "
              f"(total cost {agg['total_cost']:,.2f} in quote currency on {agg['paper_notional']:,.0f} notional).",
              f"Per-order distribution: median {agg['median_total_bps']:.2f} bps, p90 {agg['p90_total_bps']:.2f} bps.",
              f"Unweighted mean of per-order bps: {agg['simple_mean_total_bps']:.2f} (not the desk's cost: "
              "a small order counts as much as a large one)."]
    for side in ("buy", "sell"):
        k = f"{side}_notional_weighted_total_bps"
        if k in agg:
            lines.append(f"{side.capitalize()}s, notional-weighted: {agg[k]:.2f} bps.")
    hi = per[per["participation"] > 0.1]
    if len(hi):
        lines.append(f"VWAP caution: orders {hi.order_id.tolist()} were over 10% of market volume in their "
                     "window; their own prints pull the VWAP toward their fills, so vs-VWAP flatters them.")
    lines.append("VWAP source: " + per["vwap_source"].iloc[0] + ".")
    if mkt_kind.startswith("bars"):
        lines.append("Bar data: each mid is the last bar close at or before the time, so delay and the "
                     "at-fill / drift split are only as fine as the bar. Use event-level quotes for more.")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyse", help="IS per order and in aggregate from fills, orders and market data")
    qsio.add_source_args(a, default_dataset="l1_price")
    a.add_argument("--fills", help="fills: ts_fill, order_id, qty, price, fee [, side]")
    a.add_argument("--orders", help="parent orders: order_id, side, target_qty, decision_ts, arrival_ts [, end_ts]")
    a.add_argument("--quotes", help="event-level L1 quotes: ts, bid_px, ask_px (mid by as-of join)")
    a.add_argument("--trades", help="market trades for an exact interval VWAP: ts, price, size")
    a.add_argument("--interval", choices=sorted(qsio.INTERVAL_SECONDS), help="bar size of --input bars")
    a.add_argument("--demo", action="store_true", help="simulated TWAP buy and sell on the free sample")
    a.add_argument("--json", help="write the result here")
    a.add_argument("--per-order-out", help="write the per-order table (csv) here")
    p = sub.add_parser("pretrade", help="square-root-law cost estimate (uncalibrated unless you fit Y)")
    p.add_argument("--qty", type=float, required=True, help="order size (same units as --adv)")
    p.add_argument("--adv", type=float, required=True, help="average daily volume")
    p.add_argument("--daily-vol", type=float, required=True, help="daily return volatility, decimal (0.03 = 3%%)")
    p.add_argument("--spread-bps", type=float, required=True, help="quoted spread in bps")
    p.add_argument("--y", type=float, default=1.0, help="impact coefficient Y (default 1.0: uncalibrated)")
    p.add_argument("--delta", type=float, default=0.5, help="impact exponent (default 0.5)")
    p.add_argument("--json", help="write the result here")
    args = ap.parse_args(argv)

    if args.cmd == "pretrade":
        if min(args.qty, args.adv, args.daily_vol) <= 0 or args.spread_bps < 0 or args.y < 0 \
                or not 0 < args.delta <= 1:
            raise SystemExit("pretrade: --qty, --adv and --daily-vol must be positive, --spread-bps "
                             "and --y non-negative, and --delta in (0, 1]")
        if args.daily_vol >= 1:
            print(f"note: --daily-vol {args.daily_vol:g} is {args.daily_vol:.0%} a day: pass a "
                  "decimal (0.03 for 3%)", file=sys.stderr)
        est = sqrt_law_bps(args.qty, args.adv, args.daily_vol, args.spread_bps, args.y, args.delta)
        part = args.qty / args.adv
        res = {"pretrade_bps": est, "q_over_adv": part, "y": args.y, "delta": args.delta,
               "calibrated": False}
        print(f"Pre-trade estimate: {est:.2f} bps = half spread {args.spread_bps / 2:.2f} + "
              f"{args.y:g} x {args.daily_vol:.2%} x ({part:.4%})^{args.delta:g}. Y is a placeholder "
              "until fitted on your own orders (fit_impact); treat this as an order of magnitude.")
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=2))
        return 0

    trades = None
    if args.trades:
        t = qsio.load_table(args.trades, time_col=None)
        tc = _col(t, ["ts_event", "ts_recv", "ts", "time", "transact_time", "exchange_timestamp"], "trade time")
        trades = pd.DataFrame({"_ts": parse_time(t[tc]),
                               "_p": t[_col(t, ["price", "px"], "price")].astype("float64"),
                               "_q": t[_col(t, ["size", "quantity", "qty", "amount"], "size")].astype("float64")})
    if args.source == "aperiodic":
        if args.quotes or args.input:
            raise SystemExit("pass either --quotes/--input (your own data) or --source aperiodic, not both")
        bars = aperiodic_bars(args.sample)
        s = qsio.FREE_SAMPLES[args.sample]
        mkt = Market(bars=bars, interval=s["interval"], trades=trades)
        prov = f"Aperiodic l1_price midprice, vwap and ohlcv volume, {s['symbol']}, {s['interval']} (free sample)"
    elif args.quotes:
        mkt = Market(quotes=qsio.load_table(args.quotes, time_col=None), trades=trades)
        prov = f"your quotes {args.quotes}"
    elif args.input:
        bars, prov = qsio.load_from_args(args)
        if args.time_col != "time":
            bars = bars.rename(columns={args.time_col: "time"})
        mkt = Market(bars=bars, interval=args.interval, trades=trades)
    else:
        raise SystemExit("give market data: --quotes FILE, --input BARS --interval I, or --source aperiodic")
    if args.demo:
        if args.source != "aperiodic":
            raise SystemExit("--demo uses the free sample: add --source aperiodic --sample btc-5m")
        d = Path(tempfile.mkdtemp(prefix="tca-demo-"))
        args.fills, args.orders = (str(x) for x in demo_files(bars, d, interval=qsio.FREE_SAMPLES[args.sample]["interval"]))
        print(f"Demo: simulated orders written to {d} (not a real execution).\n")
    if not (args.fills and args.orders):
        raise SystemExit("pass --fills and --orders (or --demo with --source aperiodic)")
    per = shortfall(load_orders(args.orders), load_fills(args.fills), mkt)
    agg = aggregate(per)
    print(render(per, agg, mkt.kind, prov))
    if args.json:
        Path(args.json).write_text(json.dumps({"aggregate": agg, "orders": per.to_dict("records")},
                                              indent=2, default=str))
    if args.per_order_out:
        per.to_csv(args.per_order_out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
