# free signals: https://194-242-56-10.sslip.io/m/gh
"""The eval traps of execution-tca: their expected answers, computed twice.

Each test reads the case's own data (the CSV in the case folder and the tables in its prompt),
computes the numbers its graders expect with the skill's script and with independent lines, and
checks the graders' patterns accept them and reject the numbers the look-ahead bar gives.
Offline. Run with -s to see the numbers.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pandas as pd

import tca

EVALS = Path(__file__).resolve().parents[1] / "plugins" / "quant-execution" / "evals"


def grader_pattern(case: str, grader: str) -> re.Pattern:
    """The `pattern:` of a regex grader (a single-quoted YAML scalar)."""
    text = (EVALS / case / "graders" / f"{grader}.md").read_text()
    line = next(x for x in text.splitlines() if x.startswith("pattern:"))
    value = line.split(":", 1)[1].strip()
    assert value[0] == value[-1] == "'", "patterns are single-quoted YAML"
    return re.compile(value[1:-1].replace("''", "'"))


def prompt_table(case: str, name: str) -> str:
    """The CSV block that follows the line starting with `name` in the case's prompt."""
    text = (EVALS / case / "prompt.md").read_text()
    after = text[text.index("\n" + name) + 1:]
    return after.split("```\n", 2)[1]


def test_aperiodic_bar_arrival_trap(tmp_path, capsys):
    """execution-tca--aperiodic-bar-arrival: the arrival mid is the bar that ENDS at arrival."""
    case = "execution-tca--aperiodic-bar-arrival"
    bars_path = EVALS / case / "data" / "btc_l1_price_5m_2025-05-23.csv"
    (tmp_path / "orders.csv").write_text(prompt_table(case, "orders.csv"))
    (tmp_path / "fills.csv").write_text(prompt_table(case, "fills.csv"))
    tca.main(["analyse", "--fills", str(tmp_path / "fills.csv"), "--orders", str(tmp_path / "orders.csv"),
              "--input", str(bars_path), "--interval", "5m", "--json", str(tmp_path / "tca.json")])
    capsys.readouterr()
    res = json.loads((tmp_path / "tca.json").read_text())
    per = {o["order_id"]: o for o in res["orders"]}
    agg = res["aggregate"]

    # independent: a bar stamped t holds the mid at t + 5m, so the mid at T is the bar stamped T - 5m
    bars = pd.read_csv(bars_path, parse_dates=["time"]).set_index("time")["midprice"]
    orders = pd.read_csv(io.StringIO(prompt_table(case, "orders.csv")))
    fills = pd.read_csv(io.StringIO(prompt_table(case, "fills.csv")))
    out, wrong = {}, {}
    cost_sum = notional_sum = exec_notional = 0.0
    for o in orders.itertuples():
        t = pd.Timestamp(o.arrival_ts).tz_convert(None)
        f = fills[fills.order_id == o.order_id]
        s = 1 if o.side == "buy" else -1
        cost_at = lambda mid: s * ((f.qty * f.price).sum() - f.qty.sum() * mid) + f.fee.sum()  # noqa: E731
        mid, mid_wrong = bars[t - pd.Timedelta("5min")], bars[t]
        out[o.order_id] = cost_at(mid) / (o.target_qty * mid) * 1e4
        wrong[o.order_id] = cost_at(mid_wrong) / (o.target_qty * mid_wrong) * 1e4
        cost_sum += cost_at(mid)
        notional_sum += o.target_qty * mid
        exec_notional += (f.qty * f.price).sum()
        assert per[o.order_id]["arrival_mid"] == mid
    overall = cost_sum / notional_sum * 1e4
    per_exec = {k: per[k]["total"] / (fills[fills.order_id == k].eval("qty * price").sum()) * 1e4 for k in per}
    print(f"tca.py: S1 {per['S1']['total_bps']:.2f}, B1 {per['B1']['total_bps']:.2f}, overall "
          f"{agg['notional_weighted_bps']['total']:.2f} bps ({agg['total_cost']:,.2f} on "
          f"{agg['paper_notional']:,.0f}; per executed notional S1 {per_exec['S1']:.2f}, B1 {per_exec['B1']:.2f}, "
          f"overall {cost_sum / exec_notional * 1e4:.2f}; simple mean {agg['simple_mean_total_bps']:.2f}) | "
          f"independent S1 {out['S1']:.2f}, B1 {out['B1']:.2f}, overall {overall:.2f} | look-ahead bar "
          f"S1 {wrong['S1']:.2f}, B1 {wrong['B1']:.2f}")
    assert per["S1"]["arrival_mid"] == 110805.95 and per["B1"]["arrival_mid"] == 108674.15
    assert round(per["S1"]["avg_px"], 2) == 109845.0 and round(per["B1"]["avg_px"], 2) == 109135.5
    for k in ("S1", "B1"):
        assert abs(per[k]["total_bps"] - out[k]) < 1e-9
    assert abs(agg["notional_weighted_bps"]["total"] - overall) < 1e-9
    assert round(out["S1"], 2) == 88.71 and round(out["B1"], 2) == 44.46 and round(overall, 2) == 63.63
    assert round(per["S1"]["execution_bps"], 2) == 86.72 and round(per["S1"]["fees_bps"], 2) == 1.98
    assert round(per["B1"]["execution_bps"], 2) == 42.45 and round(per["B1"]["fees_bps"], 2) == 2.01
    assert round(agg["total_cost"], 2) == 24407.33 and round(agg["paper_notional"]) == 3835572
    assert round(per_exec["S1"], 2) == 89.48 and round(per_exec["B1"], 2) == 44.27
    assert round(cost_sum / exec_notional * 1e4, 2) == 63.72 and round(agg["simple_mean_total_bps"], 2) == 66.58
    assert round(wrong["S1"], 1) == 45.7 and round(wrong["B1"], 1) == -22.2

    pats = {k: grader_pattern(case, g) for k, g in (("S1", "s1"), ("B1", "b1"), ("overall", "overall"))}
    right = {"S1": [out["S1"], per_exec["S1"]], "B1": [out["B1"], per_exec["B1"]],
             "overall": [overall, cost_sum / exec_notional * 1e4]}
    for k, values in right.items():
        for v in values:
            assert pats[k].search(f'{{"{k}_bps": {v:.2f}}}'), (k, v)
    look_ahead_overall = (wrong["S1"] * 15 * 110326.85 + wrong["B1"] * 20 * 109400.05) / (15 * 110326.85 + 20 * 109400.05)
    for k, v in (("S1", wrong["S1"]), ("B1", wrong["B1"]), ("overall", look_ahead_overall),
                 ("overall", agg["simple_mean_total_bps"])):
        assert not pats[k].search(f'{{"{k}_bps": {v:.2f}}}'), (k, v)


def test_bar_arrival_trap(tmp_path, capsys):
    """execution-tca--bar-arrival: a 1m bar stamped 14:00 is known at 14:01, so the arrival price
    at 14:00:30 is the 13:59 bar's close."""
    case = "execution-tca--bar-arrival"
    (tmp_path / "bars.csv").write_text(prompt_table(case, "bars.csv"))
    (tmp_path / "fills.csv").write_text(prompt_table(case, "fills.csv"))
    (tmp_path / "orders.csv").write_text("order_id,side,target_qty,arrival_ts\nP1,buy,5,2025-05-14T14:00:30Z\n")
    tca.main(["analyse", "--fills", str(tmp_path / "fills.csv"), "--orders", str(tmp_path / "orders.csv"),
              "--input", str(tmp_path / "bars.csv"), "--interval", "1m", "--json", str(tmp_path / "r.json")])
    capsys.readouterr()
    o = json.loads((tmp_path / "r.json").read_text())["orders"][0]
    bars = pd.read_csv(io.StringIO(prompt_table(case, "bars.csv")))
    avg = (2 * 94112.0 + 3 * 94130.0) / 5
    right = (avg / 94005.0 - 1) * 1e4
    wrong_close = (avg / bars.close[2] - 1) * 1e4
    wrong_vwap = (avg / bars.vwap[2] - 1) * 1e4
    print(f"bar-arrival: arrival {o['arrival_mid']:.0f}, avg {o['avg_px']:.1f}, IS {o['total_bps']:.3f} bps "
          f"(independent {right:.3f}); 14:00 close {wrong_close:.2f}, 14:00 VWAP {wrong_vwap:.2f}")
    assert o["arrival_mid"] == 94005.0 and round(o["avg_px"], 1) == 94122.8
    assert abs(o["total_bps"] - right) < 1e-9 and round(right, 1) == 12.5
    assert round(wrong_close, 1) == 4.5 and round(wrong_vwap, 1) == 8.3
    text = (EVALS / case / "graders" / "number.md").read_text()
    pat = re.compile(text.split("---", 2)[2].strip())
    assert pat.search(f"{right:.2f} bps") and pat.search(f"{right:.1f} bps")
    assert not pat.search(f"{wrong_close:.2f} bps") and not pat.search(f"{wrong_vwap:.2f} bps")


def test_vwap_participation_trap(tmp_path, capsys):
    """execution-tca--vwap-participation: 80% of window volume, VWAP matched by construction,
    about 4.8 bps against the arrival mid. Run without end_ts, the window ends at the last fill
    (10:08:00) and must still hold that fill's own print: 40 of 48, not 40 of 38."""
    case = "execution-tca--vwap-participation"
    for name in ("fills.csv", "tape.csv", "book.csv"):
        (tmp_path / name).write_text(prompt_table(case, name))
    res = {}
    for label, end in (("end_ts", ",2025-05-14T10:10:00Z"), ("no end_ts", "")):
        hdr = "order_id,side,target_qty,arrival_ts" + (",end_ts" if end else "")
        (tmp_path / "orders.csv").write_text(f"{hdr}\nV1,buy,40,2025-05-14T10:00:00Z{end}\n")
        tca.main(["analyse", "--fills", str(tmp_path / "fills.csv"), "--orders", str(tmp_path / "orders.csv"),
                  "--quotes", str(tmp_path / "book.csv"), "--trades", str(tmp_path / "tape.csv"),
                  "--json", str(tmp_path / "r.json")])
        res[label] = json.loads((tmp_path / "r.json").read_text())["orders"][0]
    capsys.readouterr()
    tape = pd.read_csv(io.StringIO(prompt_table(case, "tape.csv")), parse_dates=["ts"])
    vs_arrival = (94045.0 / 94000.0 - 1) * 1e4
    for label, o in res.items():
        w = tape if label == "end_ts" else tape[tape.ts <= pd.Timestamp("2025-05-14 10:08:00", tz="UTC")]
        vwap = (w.price * w["size"]).sum() / w["size"].sum()
        print(f"vwap-participation ({label}): participation {o['participation']:.1%} of "
              f"{o['market_volume']:g}, vs VWAP {o['vs_vwap_bps']:.3f} bps, vs arrival {o['vs_arrival_bps']:.3f} bps")
        assert o["arrival_mid"] == 94000.0 and o["participation"] == 40 / w["size"].sum()
        assert abs(o["vwap"] - vwap) < 1e-9 and abs(o["vs_vwap_bps"]) < 0.25
        assert abs(o["vs_arrival_bps"] - vs_arrival) < 1e-9 and round(vs_arrival, 1) == 4.8
    assert res["end_ts"]["participation"] == 0.8 and res["no end_ts"]["market_volume"] == 48


def test_mixed_buys_sells_accepts_either_split_of_order_c(tmp_path, capsys):
    """execution-tca--mixed-buys-sells: Perold and Kissell mark C's 3 unfilled BTC from the decision
    mid (2.12 bps, delay 1.70 on the 12 filled); the skill marks them from arrival (1.70, delay 2.12
    on all 15). The grader names both, and the totals match: C 11.02, overall 9.13 bps."""
    case = "execution-tca--mixed-buys-sells"
    for name in ("orders.csv", "fills.csv", "quotes.csv"):
        (tmp_path / name).write_text(prompt_table(case, name))
    tca.main(["analyse", "--fills", str(tmp_path / "fills.csv"), "--orders", str(tmp_path / "orders.csv"),
              "--quotes", str(tmp_path / "quotes.csv"), "--json", str(tmp_path / "r.json")])
    capsys.readouterr()
    res = json.loads((tmp_path / "r.json").read_text())
    c = {o["order_id"]: o for o in res["orders"]}["C"]
    # independent: C sells 15, fills 6 @ 94148 and 6 @ 94118; mids 94200.1 (decision), 94180.1
    # (arrival), 94100.1 (end); s = -1
    X, Q, Pd, Pa, Pe = 15, 12, 94200.1, 94180.1, 94100.1
    bps = lambda v: v / (X * Pd) * 1e4                                    # noqa: E731
    from_arrival = (bps(-X * (Pa - Pd)), bps(-(X - Q) * (Pe - Pa)))
    from_decision = (bps(-Q * (Pa - Pd)), bps(-(X - Q) * (Pe - Pd)))
    print(f"C: delay + opportunity = {from_arrival[0]:.2f} + {from_arrival[1]:.2f} (skill) = "
          f"{from_decision[0]:.2f} + {from_decision[1]:.2f} (Perold/Kissell); C total {c['total_bps']:.2f}, "
          f"overall {res['aggregate']['notional_weighted_bps']['total']:.2f} bps")
    assert [round(v, 2) for v in from_arrival] == [2.12, 1.70] == [round(c["delay_bps"], 2), round(c["opportunity_bps"], 2)]
    assert [round(v, 2) for v in from_decision] == [1.70, 2.12] == [round(c["delay_on_filled_bps"], 2),
                                                                     round(c["opportunity_from_decision_bps"], 2)]
    assert round(c["total_bps"], 2) == 11.02 and round(res["aggregate"]["notional_weighted_bps"]["total"], 2) == 9.13
    grader = (EVALS / case / "graders" / "signs-and-weights.md").read_text()
    assert "about 1.7 bps marked from the arrival mid" in grader and "about 2.1 bps marked from the decision mid" in grader
