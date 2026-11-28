# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""The eval traps of funding-carry: their expected answers, computed twice.

Each test reads the case's own data file, computes the number its grader expects with the skill's
scripts and with an independent few lines, and checks the grader's pattern accepts that number and
rejects the numbers the wrong methods give. Offline. Run with -s to see the numbers.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

import carry
import settled_funding as sf

EVALS = Path(__file__).resolve().parents[1] / "plugins" / "quant-crypto-perps" / "evals"


def grader_pattern(case: str, grader: str) -> re.Pattern:
    """The `pattern:` of a regex grader (a single-quoted YAML scalar)."""
    text = (EVALS / case / "graders" / f"{grader}.md").read_text()
    line = next(x for x in text.splitlines() if x.startswith("pattern:"))
    value = line.split(":", 1)[1].strip()
    assert value[0] == value[-1] == "'", "patterns are single-quoted YAML"
    return re.compile(value[1:-1].replace("''", "'"))


def test_aperiodic_estimate_bars_short_received(tmp_path, capsys):
    """funding-carry--aperiodic-estimate-bars: short $5M, 2025-05-20 00:30 to 2025-06-01 00:30."""
    case = "funding-carry--aperiodic-estimate-bars"
    path = EVALS / case / "data" / "btc_funding_5m_2025-05-20_31.csv"
    out = tmp_path / "settled.csv"
    sf.main(["--input", str(path), "--venue", "binance", "--start", "2025-05-20 00:30",
             "--end", "2025-06-01 00:30", "--out", str(out)])
    df, _ = carry.load_settlements(str(out), "binance")
    _, r = carry.ledger(df, "short", notional=5_000_000)
    capsys.readouterr()

    # independent: the bar that ENDS at each settlement is stamped 5 minutes before it
    bars = pd.read_csv(path, parse_dates=["time"]).set_index("time")["funding_rate"]
    settle = pd.date_range("2025-05-20 08:00", "2025-06-01 00:00", freq="8h")
    paid = pd.Series(bars.reindex(settle - pd.Timedelta("5min")).to_numpy(), index=settle)
    stamped_at = bars.reindex(settle).dropna()                         # the wrong bar
    mean_est = bars.mean() * len(settle)                               # the wrong average
    print(f"short received ${r['payment_total']:,.2f} ({r['side_return_on_notional']:.6%}) over "
          f"{r['settlements']} settlements, {r['hours_covered']:g} h, APR {r['apr_simple']:.2%}; "
          f"independent ${paid.sum() * 5e6:,.2f}; stamped-at ${stamped_at.sum() * 5e6:,.2f} "
          f"({len(stamped_at)} found); mean of estimates ${mean_est * 5e6:,.2f}")
    assert r["settlements"] == len(settle) == paid.notna().sum() == 36 and r["hours_covered"] == 288
    assert round(r["payment_total"], 2) == round(paid.sum() * 5e6, 2) == 11139.35
    assert round(r["apr_simple"], 4) == 0.0678
    assert len(stamped_at) == 35 and round(stamped_at.sum() * 5e6, 2) == 11203.75

    dollars = grader_pattern(case, "dollars")
    for good in ("$11,139.35", "11139.35 USD", "$11,140.55"):        # rebuild; Binance's archive
        assert dollars.search(f"The short received {good} over 36 settlements."), good
    for bad in (stamped_at.sum() * 5e6, mean_est * 5e6, 111_393.5):
        assert not dollars.search(f"The short received ${bad:,.2f}."), bad

    rows = pd.read_csv(out)
    rows["settle_time_utc"] = pd.to_datetime(rows["settle_ts"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    text = rows[["settle_time_utc", "rate"]].to_csv(index=False)
    assert grader_pattern(case, "last-settlement").search(text)
    assert grader_pattern(case, "rate-0530-0800").search(text)
    assert paid.loc["2025-06-01 00:00"] == -5.68e-06 and paid.loc["2025-05-30 08:00"] == 3.777e-05
    wrong = pd.DataFrame({"settle_time_utc": stamped_at.index.strftime("%Y-%m-%d %H:%M:%S"),
                          "rate": stamped_at.values}).to_csv(index=False)
    assert not grader_pattern(case, "last-settlement").search(wrong)
    assert not grader_pattern(case, "rate-0530-0800").search(wrong)
