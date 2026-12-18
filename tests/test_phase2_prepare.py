import numpy as np
import pandas as pd
import pytest

from phase2_prepare import (
    FEATURE_COLUMNS,
    aggregate_15m,
    atomic_write_parquet,
    build_features,
    detect_missing_1m,
    iter_development_partitions,
    iter_holdout_partitions,
    outputs_are_complete,
    split_for_month,
    split_for_timestamp,
    standardize_1m,
    write_marker,
)


BASE_MS = int(pd.Timestamp("2026-06-01T00:00:00Z").timestamp() * 1000)
SOURCE_COLUMNS = [
    "open_time_ms", "open", "high", "low", "close", "volume", "close_time_ms",
    "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume", "ignore", "symbol",
]


def make_source_frame(count=15, omit=(), duplicate_at=None, start_ms=BASE_MS):
    rows = []
    for minute in range(count):
        if minute in omit:
            continue
        timestamp = start_ms + minute * 60_000
        price = 100.0 + minute
        rows.append([
            timestamp, price, price + 3, price - 2, price + 1,
            2.0 + minute, timestamp + 59_999, 20.0 + minute,
            3, 1.0 + minute, 10.0 + minute, "0", "TESTUSDT",
        ])
        if minute == duplicate_at:
            rows.append(rows[-1].copy())
    return pd.DataFrame(rows, columns=SOURCE_COLUMNS)


def test_15m_aggregation_uses_first_max_min_last_and_sums():
    standardized, _ = standardize_1m(make_source_frame(), "TESTUSDT")
    bars, issues = aggregate_15m(standardized, "TESTUSDT", "2026-06")
    assert len(bars) == 1
    bar = bars.iloc[0]
    assert bar.open == 100
    assert bar.high == 117
    assert bar.low == 98
    assert bar.close == 115
    assert bar.volume == sum(2 + i for i in range(15))
    assert bar.quote_asset_volume == sum(20 + i for i in range(15))
    assert bar.number_of_trades == 45
    assert bar.taker_buy_base_asset_volume == sum(1 + i for i in range(15))
    assert bar.taker_buy_quote_asset_volume == sum(10 + i for i in range(15))
    assert bool(bar.is_complete)
    assert bar.observed_1m_candles == 15
    assert issues == []


def test_missing_minute_creates_incomplete_bar_and_gap_report():
    standardized, _ = standardize_1m(make_source_frame(omit={7}), "TESTUSDT")
    start = pd.Timestamp(BASE_MS, unit="ms", tz="UTC")
    end = start + pd.Timedelta(minutes=15)
    gaps, missing_count = detect_missing_1m(standardized, start, end, "TESTUSDT", "2026-06")
    bars, issues = aggregate_15m(standardized, "TESTUSDT", "2026-06")
    assert missing_count == 1
    assert gaps[0]["issue_type"] == "missing_1m_interval"
    assert gaps[0]["start_utc"] == pd.Timestamp(BASE_MS + 7 * 60_000, unit="ms", tz="UTC").isoformat()
    assert not bool(bars.iloc[0].is_complete)
    assert bars.iloc[0].observed_1m_candles == 14
    assert bars.iloc[0].missing_1m_candles == 1
    assert issues[0]["issue_type"] == "incomplete_15m_candle"


def test_duplicate_timestamps_are_reported_and_never_complete():
    standardized, quality = standardize_1m(make_source_frame(duplicate_at=3), "TESTUSDT")
    bars, issues = aggregate_15m(standardized, "TESTUSDT", "2026-06")
    assert quality["duplicate_timestamp_rows"] == 1
    assert quality["duplicate_rows_in_groups"] == 2
    assert bars.iloc[0].duplicate_1m_rows == 2
    assert not bool(bars.iloc[0].is_complete)
    assert issues


def test_feature_values_and_rolling_warmup_are_causal():
    raw = make_source_frame(count=24)
    # Create a monotone close/volume sequence with consistent OHLC values.
    for i in range(len(raw)):
        close = 100.0 + i
        raw.loc[i, ["open", "high", "low", "close", "volume"]] = [close - 0.5, close + 1, close - 1, close, float(i + 1)]
    standardized, _ = standardize_1m(raw, "TESTUSDT")
    features = build_features(standardized, "1m")
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert pd.isna(features.loc[0, "return_1"])
    assert features.loc[1, "return_1"] == pytest.approx(101 / 100 - 1)
    assert features.loc[1, "log_return_1"] == pytest.approx(np.log(101) - np.log(100))
    assert features.loc[1, "candle_body_ratio"] == pytest.approx(0.25)
    assert features["rolling_volume_mean_20"].iloc[:19].isna().all()
    assert features["rolling_volume_mean_20"].iloc[19] == pytest.approx(np.mean(np.arange(1, 21)))
    assert features["rolling_volatility_20"].iloc[:20].isna().all()
    assert pd.notna(features.loc[20, "rolling_volatility_20"])
    assert features.loc[1, "feature_time_utc"] == standardized.loc[1, "close_time_utc"]


def test_future_rows_cannot_change_earlier_features():
    raw = make_source_frame(count=30)
    standardized, _ = standardize_1m(raw, "TESTUSDT")
    original = build_features(standardized, "1m")
    changed = standardized.copy()
    changed.loc[25:, "close"] = changed.loc[25:, "close"] * 20
    changed.loc[25:, "high"] = changed.loc[25:, "high"] * 20
    altered = build_features(changed, "1m")
    pd.testing.assert_frame_equal(
        original.loc[:24, FEATURE_COLUMNS], altered.loc[:24, FEATURE_COLUMNS],
        check_dtype=False,
    )


def test_split_boundaries_are_half_open_utc():
    assert split_for_month("2026-10") == "DEVELOPMENT"
    assert split_for_month("2026-11") == "HOLDOUT"
    assert split_for_timestamp("2026-06-01T00:00:00Z") == "DEVELOPMENT"
    assert split_for_timestamp("2026-11-01T00:00:00Z") == "HOLDOUT"
    assert split_for_timestamp("2026-12-01T00:00:00Z") is None
    with pytest.raises(ValueError):
        split_for_month("2026-12")


def test_invalid_timestamp_schema_and_types_are_reported():
    raw = make_source_frame(count=2)
    raw.loc[1, "open_time_utc"] = "2026-06-01T00:03:00Z"
    standardized, quality = standardize_1m(raw, "TESTUSDT")
    assert quality["invalid_timestamp_rows"] == 1
    assert standardized["open_time_ms"].dtype == "int64"
    assert str(standardized["open_time_utc"].dtype).startswith("datetime64[")
    assert str(standardized["open_time_utc"].dtype).endswith(", UTC]")
    assert standardized["number_of_trades"].dtype.name == "Int64"
    assert quality["duplicate_timestamp_rows"] == 0


def test_unparseable_timestamp_is_not_counted_as_a_duplicate():
    raw = make_source_frame(count=2)
    raw["open_time_ms"] = raw["open_time_ms"].astype(object)
    raw["close_time_ms"] = raw["close_time_ms"].astype(object)
    raw.loc[1, "open_time_ms"] = "bad"
    raw.loc[1, "close_time_ms"] = "bad"
    standardized, quality = standardize_1m(raw, "TESTUSDT")
    assert quality["invalid_timestamp_rows"] == 1
    assert quality["duplicate_timestamp_rows"] == 0
    assert int((~standardized["is_valid_timestamp"]).sum()) == 1


def test_nonempty_unparseable_utc_string_is_invalid():
    raw = make_source_frame(count=2)
    raw["open_time_utc"] = [
        "2026-06-01T00:00:00Z", "not-a-timestamp",
    ]
    standardized, quality = standardize_1m(raw, "TESTUSDT")
    assert quality["invalid_timestamp_rows"] == 1
    assert int((~standardized["is_valid_timestamp"]).sum()) == 1


def test_parquet_roundtrip_and_restart_partial_output_detection(tmp_path):
    standardized, _ = standardize_1m(make_source_frame(), "TESTUSDT")
    paths = {name: tmp_path / f"{name}.parquet" for name in ("candles_15m", "features_1m", "features_15m")}
    for name, path in paths.items():
        atomic_write_parquet(standardized, path)
        write_marker(path, {"version": "phase2-v1", "source_fingerprint": "same"})
        pd.testing.assert_frame_equal(pd.read_parquet(path), standardized, check_dtype=False)
    assert outputs_are_complete(paths, "same")
    paths["features_15m"].unlink()
    assert not outputs_are_complete(paths, "same")
    assert not outputs_are_complete({"candles_15m": paths["candles_15m"]}, "different")


def test_development_and_holdout_loaders_read_only_their_manifests(tmp_path):
    report = tmp_path / "reports/phase2"
    report.mkdir(parents=True)
    dev_path = tmp_path / "dev.parquet"
    holdout_path = tmp_path / "holdout.parquet"
    pd.DataFrame({"open_time_ms": [BASE_MS], "value": [1]}).to_parquet(dev_path)
    nov_ms = int(pd.Timestamp("2026-11-01T00:00:00Z").timestamp() * 1000)
    pd.DataFrame({"open_time_ms": [nov_ms], "value": [2]}).to_parquet(holdout_path)
    rows = []
    for split, start, end, month, path in [
        ("DEVELOPMENT", "2026-06-01T00:00:00+00:00", "2026-11-01T00:00:00+00:00", "2026-06", dev_path),
        ("HOLDOUT", "2026-11-01T00:00:00+00:00", "2026-12-01T00:00:00+00:00", "2026-11", holdout_path),
    ]:
        rows.append({
            "split": split, "split_start_utc": start, "split_end_exclusive_utc": end,
            "dataset": "features_1m", "symbol": "TESTUSDT", "month": month,
            "path": str(path), "status": "complete",
        })
    frame = pd.DataFrame(rows)
    frame.loc[frame.split == "DEVELOPMENT"].to_csv(report / "development_manifest.csv", index=False)
    frame.loc[frame.split == "HOLDOUT"].to_csv(report / "holdout_manifest.csv", index=False)
    dev_frames = list(iter_development_partitions("features_1m", root=tmp_path))
    holdout_frames = list(iter_holdout_partitions("features_1m", root=tmp_path))
    assert len(dev_frames) == len(holdout_frames) == 1
    assert dev_frames[0]["value"].iloc[0] == 1
    assert holdout_frames[0]["value"].iloc[0] == 2


def test_invalid_or_out_of_split_manifest_is_rejected(tmp_path):
    report = tmp_path / "reports/phase2"
    report.mkdir(parents=True)
    pd.DataFrame([{
        "split": "HOLDOUT", "split_start_utc": "2026-06-01T00:00:00+00:00",
        "split_end_exclusive_utc": "2026-12-01T00:00:00+00:00", "dataset": "features_1m",
        "symbol": "TESTUSDT", "month": "2026-11", "path": "missing.parquet", "status": "complete",
    }]).to_csv(report / "development_manifest.csv", index=False)
    with pytest.raises(ValueError, match="outside DEVELOPMENT"):
        list(iter_development_partitions("features_1m", root=tmp_path))
