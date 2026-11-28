# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Known answers for the shared data layer, tools/shared/qsio.py (copied into every skill)."""
import argparse

import pandas as pd
import pytest

import qsio

T0 = pd.Timestamp("2025-05-01 00:00", tz="UTC")


@pytest.mark.parametrize("scale", [1, 1_000, 1_000_000, 1_000_000_000])
def test_epoch_numbers_get_their_unit_from_their_magnitude(tmp_path, scale, capsys):
    # Binance's aggTrades `T` is milliseconds; pd.to_datetime would read it as nanoseconds (1970).
    sec = int(T0.timestamp())
    f = tmp_path / "t.csv"
    pd.DataFrame({"time": [sec * scale, (sec + 300) * scale], "x": [1.0, 2.0]}).to_csv(f, index=False)
    df = qsio.load_table(f)
    assert df["time"].iloc[0] == T0 and df["time"].iloc[1] == T0 + pd.Timedelta("5min")
    assert "epoch" in capsys.readouterr().err


def test_unparseable_or_missing_time_is_an_error_not_a_nat(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("time,x\n2025-05-01 00:00,1\n,2\n2025-05-01 00:10,3\n")
    with pytest.raises(ValueError, match="1 empty or unparseable value"):
        qsio.load_table(f)


def test_unsorted_and_duplicated_time_are_errors(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("time,x\n2025-05-01 00:05,1\n2025-05-01 00:00,2\n")
    with pytest.raises(ValueError, match="not sorted"):
        qsio.load_table(f)
    f.write_text("time,x\n2025-05-01 00:00,1\n2025-05-01 00:00,2\n")
    with pytest.raises(ValueError, match="1 duplicated"):
        qsio.load_table(f)


def test_a_parquet_time_index_comes_back_as_the_time_column(tmp_path):
    f = tmp_path / "t.parquet"
    idx = pd.date_range(T0, periods=3, freq="5min", name="time")
    pd.DataFrame({"x": pd.Series([1, 2, 3], dtype="float32").to_numpy()}, index=idx).to_parquet(f)
    df = qsio.load_table(f)
    assert list(df.columns) == ["time", "x"] and df["x"].dtype == "float64"
    assert df["time"].iloc[-1] == T0 + pd.Timedelta("10min")


def test_compressed_csv_and_tsv_load(tmp_path):
    frame = pd.DataFrame({"time": ["2025-05-01 00:00", "2025-05-01 00:05"], "x": [1.0, 2.0]})
    gz = tmp_path / "t.csv.gz"
    frame.to_csv(gz, index=False)
    tsv = tmp_path / "t.tsv"
    frame.to_csv(tsv, index=False, sep="\t")
    for f in (gz, tsv):
        assert qsio.load_table(f)["x"].sum() == 3.0
    other = tmp_path / "t.json"
    other.write_text("{}")
    with pytest.raises(ValueError, match="expected .parquet or .csv"):
        qsio.load_table(other)


def test_periods_per_year():
    assert qsio.periods_per_year("5m") == 105_120
    assert qsio.periods_per_year("1d") == 365 and qsio.periods_per_year("1d", "equity") == 252
    assert qsio.periods_per_year(300) == 105_120
    assert qsio.periods_per_year("1w", "equity") == 52
    with pytest.raises(ValueError, match="unknown interval"):
        qsio.periods_per_year("5min")
    with pytest.raises(ValueError, match="positive"):
        qsio.periods_per_year(0)


def test_add_known_at_is_the_bar_close_for_left_labels():
    df = pd.DataFrame({"time": [T0]})
    assert qsio.add_known_at(df, "5m")["known_at"].iloc[0] == T0 + pd.Timedelta("5min")
    assert qsio.add_known_at(df, "5m", label="right")["known_at"].iloc[0] == T0
    with pytest.raises(ValueError, match="label"):
        qsio.add_known_at(df, "5m", label="center")


def test_input_and_the_aperiodic_source_are_exclusive():
    ap = argparse.ArgumentParser()
    qsio.add_source_args(ap, "ohlcv")
    with pytest.raises(SystemExit, match="not both"):
        qsio.load_from_args(ap.parse_args(["--input", "x.csv", "--source", "aperiodic"]))
    with pytest.raises(SystemExit, match="--input"):
        qsio.load_from_args(ap.parse_args([]))


def test_a_bad_input_file_is_a_message_from_the_cli_not_a_traceback(tmp_path):
    ap = argparse.ArgumentParser()
    qsio.add_source_args(ap)
    with pytest.raises(SystemExit, match="does not exist"):
        qsio.load_from_args(ap.parse_args(["--input", str(tmp_path / "missing.csv")]))


def test_a_long_table_is_checked_per_key(tmp_path):
    f = tmp_path / "long.csv"
    f.write_text("time,asset,ret\n2025-05-01,A,0.1\n2025-05-01,B,0.2\n2025-05-02,A,0.3\n2025-05-02,B,0.4\n")
    with pytest.raises(ValueError, match="duplicated 'time'"):
        qsio.load_table(f)
    assert len(qsio.load_table(f, keys=("asset",))) == 4
    f.write_text("time,asset,ret\n2025-05-01,A,0.1\n2025-05-01,A,0.2\n")
    with pytest.raises(ValueError, match=r"1 duplicated \(time, asset\) rows"):
        qsio.load_table(f, keys=("asset",))
    f.write_text("time,asset,ret\n2025-05-02,A,0.1\n2025-05-01,A,0.2\n")
    with pytest.raises(ValueError, match="within each asset"):
        qsio.load_table(f, keys=("asset",))


# ----------------------------------------------------------------------------- regressions
@pytest.mark.parametrize("raw, first", [
    ([20250501, 20250502], T0),                                           # YYYYMMDD, not 1970-08-23
    ([20250501000000, 20250501000500], T0),                               # YYYYMMDDHHMMSS, not 2611
    (["20250501", "20250502"], T0),                                       # the same, saved as text
    (["1746057600000", "1746057600300"], T0),                             # ms epochs saved as text
    ([1746057600.123, 1746057600.5], T0 + pd.Timedelta("123ms")),         # float s: no sub-us noise
    (["2025-05-01T00:00:00Z", "2025-05-01T00:00:00.5Z"], T0),             # ISO 8601, varying shape
])
def test_calendar_integers_text_epochs_and_float_noise(raw, first):
    t = qsio.to_utc(pd.Series(raw), "time")
    assert t.iloc[0] == first


@pytest.mark.parametrize("raw, msg", [
    ([1735689599000, 1735689600000000], "mixes epoch units"),       # Binance spot: ms until 2024, us from 2025
    ([1746057600000, 1746057600000, 9e18], "mixes epoch units"),   # one garbage value read all as ns
    ([0, 1746057600000], "zero epoch"),                           # a 0 placeholder read as 1970-01-01
    ([45778.0, 45779.0], "before 1973"),                          # Excel serial dates
    ([20250231, 20250301], "before 1973"),                        # an impossible YYYYMMDD
])
def test_epoch_columns_that_would_parse_silently_wrong_are_errors(raw, msg):
    with pytest.raises(ValueError, match=msg):
        qsio.to_utc(pd.Series(raw), "time")


def test_monthly_bars_are_known_at_the_next_month_not_30_days_later():
    """1mo = 30.44 days: January's bar was 'known' on Jan 31 10:29, before the month had ended."""
    df = pd.DataFrame({"time": pd.to_datetime(["2025-01-01", "2025-02-01"], utc=True)})
    k = qsio.add_known_at(df, "1mo")["known_at"]
    assert list(k) == list(pd.to_datetime(["2025-02-01", "2025-03-01"], utc=True))
    assert qsio.bar_close(df["time"], "1h").iloc[0] == pd.Timestamp("2025-01-01 01:00", tz="UTC")
    with pytest.raises(ValueError, match="unknown interval"):
        qsio.add_known_at(df, "2h")


def test_periods_per_year_from_seconds_matches_the_named_interval():
    """A median spacing of 7 days on the equity calendar was 252 / 7 = 36 a year, not 52."""
    for cal in ("24/7", "equity"):
        assert qsio.periods_per_year(7 * 86400, cal) == qsio.periods_per_year("1w", cal) == 52
        assert qsio.periods_per_year(31 * 86400, cal) == qsio.periods_per_year("1mo", cal) == 12
    assert qsio.periods_per_year(86400, "equity") == 252 and qsio.periods_per_year(3600) == 8760


def test_read_raw_keeps_an_unsorted_file_as_it_is(tmp_path):
    """check_data and asof_join read .pq and .tsv too (they used pd.read_csv on anything not .parquet)."""
    frame = pd.DataFrame({"time": ["2025-05-01 00:05", "2025-05-01 00:00"], "x": [1.0, 2.0]})
    pq, tsv = tmp_path / "t.pq", tmp_path / "t.tsv"
    frame.to_parquet(pq)
    frame.to_csv(tsv, index=False, sep="\t")
    for f in (pq, tsv):
        assert qsio.read_raw(f)["time"].tolist() == frame["time"].tolist()
    with pytest.raises(FileNotFoundError):
        qsio.read_raw(tmp_path / "missing.csv")
