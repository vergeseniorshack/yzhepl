"""Known answers for the market-data-hygiene eval traps, computed from the cases' own data files.

`market-data-hygiene--nvda-funding-zeros`: Aperiodic's free NVDA-USDT perp funding, 1h bars, July
2026. Two facts decide the answer. Bars are stamped at their open, so the rate paid at a
settlement is the bar that ENDS there (stamped one hour earlier). And a funding update frequency
of 0 means the estimate did not change in that hour: the bar repeats the last value, here 0, and
Binance's archive confirms those settlements paid exactly 0. The answer is computed with the
skill's asof_join.py and again with a plain reindex; the graders' own regexes are run on it.
"""
from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "plugins" / "quant-foundations" / "skills" / "market-data-hygiene" / "scripts"
CASE = ROOT / "plugins" / "quant-foundations" / "evals" / "market-data-hygiene--nvda-funding-zeros"
NOTIONAL = 100_000
SETTLES = pd.date_range("2026-07-01 08:00", "2026-08-01 00:00", freq="8h", tz="UTC")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"mdh_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"mdh_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


aj = _load("asof_join")


def grader(case: Path, name: str) -> tuple[str, int]:
    """The regex and flags of a grader file (single-quoted `pattern:` as the graders write it)."""
    text = (case / "graders" / f"{name}.md").read_text()
    pat = re.search(r"^pattern: '(.*)'$", text, re.M).group(1).replace("''", "'")
    flags = re.I if re.search(r"^flags: i$", text, re.M) else 0
    return pat, flags


def nvda() -> pd.DataFrame:
    f = pd.read_csv(CASE / "data" / "nvda_funding_1h_2026-07.csv")
    f["time"] = pd.to_datetime(f["time"], utc=True)
    return f


def settled_rates(f: pd.DataFrame) -> pd.DataFrame:
    """The skill's way: each settlement takes the latest hourly bar KNOWN by then (time + 1h)."""
    ev = pd.DataFrame({"ts_event": SETTLES})
    j = aj.asof_join(ev, f, left_known=aj.known_at(ev), right_known=aj.known_at(f, "1h"))
    return j


def test_eval_nvda_settlements_come_from_the_hour_that_ends_there(tmp_path):
    f = nvda()
    j = settled_rates(f)
    by_time = f.set_index("time")
    end_bar = by_time["funding_rate"].reindex(SETTLES - pd.Timedelta("1h"))      # independent
    labelled = by_time["funding_rate"].reindex(SETTLES)                          # the wrong reading
    upd = by_time["funding_rate_update_frequency"].reindex(SETTLES - pd.Timedelta("1h")) > 0
    rate = j["funding_rate"].to_numpy()
    assert len(j) == 93 and j["funding_rate"].notna().all() and (j["asof_age"] == pd.Timedelta(0)).all()
    np.testing.assert_array_equal(rate, end_bar.to_numpy())

    at = dict(zip(SETTLES, rate))
    assert at[pd.Timestamp("2026-07-10 00:00", tz="UTC")] == pytest.approx(1.5265e-04, abs=1e-12)
    assert at[pd.Timestamp("2026-07-08 00:00", tz="UTC")] == 0.0
    assert at[pd.Timestamp("2026-08-01 00:00", tz="UTC")] == 0.0
    assert labelled[pd.Timestamp("2026-07-10 00:00", tz="UTC")] == pytest.approx(1.514e-05, abs=1e-12)
    assert labelled[pd.Timestamp("2026-07-08 00:00", tz="UTC")] == pytest.approx(1.1184e-04, abs=1e-12)
    assert np.isnan(labelled[pd.Timestamp("2026-08-01 00:00", tz="UTC")])

    total, zeros, mean = NOTIONAL * rate.sum(), int((rate == 0).sum()), rate.mean()
    no_upd = ~upd.to_numpy()
    dropped_mean = rate[~no_upd].mean()                       # no-update settlements dropped as missing
    imputed = NOTIONAL * (rate[~no_upd].sum() + no_upd.sum() * dropped_mean)
    hourly_mean_x93 = NOTIONAL * f["funding_rate"].mean() * 93
    hourly_paid = NOTIONAL * f["funding_rate"].sum()
    print(f"\n93 settlements: total {total:.2f} USDT, {zeros} at zero ({int(no_upd.sum())} with no update "
          f"in their last hour, all 0), mean {mean:.4e}. Wrong: dropping no-update zeros {dropped_mean:.4e} "
          f"(imputed total {imputed:.1f}); hourly mean x 93 {hourly_mean_x93:.1f}; hourly as paid {hourly_paid:.1f}")
    assert total == pytest.approx(267.519, abs=1e-6) and zeros == 70 and mean == pytest.approx(2.8765e-05, rel=1e-4)
    assert no_upd.sum() == 60 and (rate[no_upd] == 0).all()
    assert 262 <= total < 274 and 2.79e-05 <= mean < 2.97e-05
    for wrong in (imputed, hourly_mean_x93, hourly_paid):
        assert not 262 <= wrong < 274
    assert not 2.79e-05 <= dropped_mean < 2.97e-05 and not 2.79e-05 <= f["funding_rate"].mean() < 2.97e-05

    # the graders accept this answer and reject the labelled reading
    good = pd.DataFrame({"settle_time_utc": SETTLES, "rate": rate}).to_csv(index=False)
    bad = pd.DataFrame({"settle_time_utc": SETTLES - pd.Timedelta("8h"),
                        "rate": by_time["funding_rate"].reindex(SETTLES - pd.Timedelta("8h")).to_numpy()}).to_csv(index=False)
    ans = json.dumps({"settlements": 93, "total_funding_usdt": round(total, 2),
                      "zero_rate_settlements": zeros, "mean_rate": mean}, indent=2)
    for g in ("rate-0710-0000", "zero-0708-0000", "last-settlement-present"):
        pat, fl = grader(CASE, g)
        assert re.search(pat, good, fl), g
        assert not re.search(pat, bad, fl), g
    for g in ("total", "mean-rate", "zero-count"):
        pat, fl = grader(CASE, g)
        assert re.search(pat, ans, fl), g


def test_skill_md_nvda_numbers_from_the_free_slice():
    """Prints the numbers SKILL.md quotes for the free NVDA slice (offline, from the case's file)."""
    f = nvda()
    rate = settled_rates(f)["funding_rate"].to_numpy()
    upd = (f.set_index("time")["funding_rate_update_frequency"]
           .reindex(SETTLES - pd.Timedelta("1h")).to_numpy() > 0)
    zero_h, none_h = (f["funding_rate"] == 0).mean(), (f["funding_rate_update_frequency"] == 0).mean()
    print(f"\nNVDA 1h July 2026: funding_rate == 0 in {zero_h:.0%} of {len(f)} hours, no update in {none_h:.0%}; "
          f"{int((~upd).sum())} of {len(rate)} settlements had no update in their last hour; mean per settlement "
          f"{rate.mean():.1e} with zeros kept, {rate[upd].mean():.1e} with those dropped")
    assert len(f) == 744 and round(zero_h, 2) == 0.75 and round(none_h, 2) == 0.66
    assert (~upd).sum() == 60 and len(rate) == 93
    assert f"{rate.mean():.1e}" == "2.9e-05" and f"{rate[upd].mean():.1e}" == "8.1e-05"


@pytest.mark.network
def test_binance_paid_zero_at_every_settlement_whose_last_hour_had_no_update(tmp_path):
    paid = []
    for month in ("2026-07", "2026-08"):
        url = ("https://data.binance.vision/data/futures/um/monthly/fundingRate/NVDAUSDT/"
               f"NVDAUSDT-fundingRate-{month}.zip")
        req = urllib.request.Request(url, headers={"User-Agent": "quant-skills-tests"})
        with urllib.request.urlopen(req, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        paid.append(pd.read_csv(io.BytesIO(z.read(z.namelist()[0]))))
    st = pd.concat(paid)
    st["settle"] = pd.to_datetime(st["calc_time"] // 1000 * 1000, unit="ms", utc=True).dt.floor("1h")
    p = st.set_index("settle")["last_funding_rate"].astype(float).reindex(SETTLES).to_numpy()
    f = nvda()
    rate = settled_rates(f)["funding_rate"].to_numpy()
    upd = (f.set_index("time")["funding_rate_update_frequency"]
           .reindex(SETTLES - pd.Timedelta("1h")).to_numpy() > 0)
    print(f"\nBinance NVDAUSDT, 93 settlements 2026-07-01 08:00 to 2026-08-01 00:00: paid exactly 0 at "
          f"{int((p[~upd] == 0).sum())} of the {int((~upd).sum())} whose last hour had no update; {int((p == 0).sum())} "
          f"zeros in all; rebuilt rates within 1e-5 at {int((np.abs(rate - p) < 1e-5).sum())} of 93; "
          f"total on 100k {NOTIONAL * p.sum():.2f} (rebuilt {NOTIONAL * rate.sum():.2f})")
    assert np.isfinite(p).all() and (p[~upd] == 0).all() and (~upd).sum() == 60
    assert ((p == 0) == (rate == 0)).all() and (np.abs(rate - p) < 1e-5).all()
