#!/usr/bin/env python3
"""Prepare Phase 1 Binance candles for later research; no strategy or model logic."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


VERSION = "phase2-v1"
MINUTE_MS = 60_000
FIFTEEN_MINUTES_MS = 15 * MINUTE_MS
ROLLING_WINDOW = 20
START_UTC = pd.Timestamp("2026-06-01T00:00:00Z")
DEV_START_UTC = pd.Timestamp("2026-06-01T00:00:00Z")
DEV_END_UTC = pd.Timestamp("2026-11-01T00:00:00Z")
HOLDOUT_START_UTC = pd.Timestamp("2026-11-01T00:00:00Z")
HOLDOUT_END_UTC = pd.Timestamp("2026-12-01T00:00:00Z")
END_UTC = HOLDOUT_END_UTC

BASE_COLUMNS = [
    "open_time_ms", "open_time_utc", "open", "high", "low", "close", "volume",
    "close_time_ms", "close_time_utc", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore", "symbol",
]
FEATURE_COLUMNS = [
    "return_1", "log_return_1", "candle_body_ratio", "upper_wick_ratio",
    "lower_wick_ratio", "high_low_range_ratio", "volume_change_1",
    "rolling_volatility_20", "rolling_volume_mean_20", "rolling_volume_std_20",
    "taker_buy_volume_ratio",
]
OUTPUT_DATASETS = ("canonical_1m", "candles_15m", "features_1m", "features_15m")
FEATURE_DEFINITIONS = [
    {"column": "symbol", "timeframes": "1m, 15m", "definition": "USDⓈ-M Futures symbol for the source partition.", "availability": "Source partition metadata."},
    {"column": "open_time_ms", "timeframes": "1m, 15m", "definition": "UTC candle open time as Unix milliseconds.", "availability": "Source timestamp; invalid values are flagged in 1m data."},
    {"column": "open_time_utc", "timeframes": "1m, 15m", "definition": "UTC candle open time derived from open_time_ms.", "availability": "Source timestamp; invalid values are flagged in 1m data."},
    {"column": "close_time_ms", "timeframes": "1m, 15m", "definition": "UTC candle close time as Unix milliseconds; complete 15m values end at the expected final minute.", "availability": "Source timestamp or derived aggregation timestamp."},
    {"column": "close_time_utc", "timeframes": "1m, 15m", "definition": "UTC candle close time derived from close_time_ms.", "availability": "Source timestamp or derived aggregation timestamp."},
    {"column": "feature_time_utc", "timeframes": "1m, 15m", "definition": "Observation timestamp equal to the candle close time.", "availability": "At or before this time, all features are available."},
    {"column": "open", "timeframes": "1m, 15m", "definition": "First traded price in the candle.", "availability": "Source field or first valid 1m open in the 15m candle."},
    {"column": "high", "timeframes": "1m, 15m", "definition": "Highest traded price in the candle.", "availability": "Source field or maximum valid 1m high in the 15m candle."},
    {"column": "low", "timeframes": "1m, 15m", "definition": "Lowest traded price in the candle.", "availability": "Source field or minimum valid 1m low in the 15m candle."},
    {"column": "close", "timeframes": "1m, 15m", "definition": "Last traded price in the candle.", "availability": "Source field or last valid 1m close in the 15m candle."},
    {"column": "volume", "timeframes": "1m, 15m", "definition": "Base-asset traded volume.", "availability": "Source field or sum of the 15 constituent 1m values."},
    {"column": "quote_asset_volume", "timeframes": "1m, 15m", "definition": "Quote-asset traded volume.", "availability": "Source field or sum of the 15 constituent 1m values."},
    {"column": "number_of_trades", "timeframes": "1m, 15m", "definition": "Trade count.", "availability": "Source field or sum of the 15 constituent 1m values."},
    {"column": "taker_buy_base_asset_volume", "timeframes": "1m, 15m", "definition": "Base-asset volume from taker-buy trades.", "availability": "Source field or sum of the 15 constituent 1m values."},
    {"column": "taker_buy_quote_asset_volume", "timeframes": "1m, 15m", "definition": "Quote-asset volume from taker-buy trades.", "availability": "Source field or sum of the 15 constituent 1m values."},
    {"column": "ignore", "timeframes": "1m", "definition": "Original Binance kline ignore field, retained for traceability.", "availability": "Source field."},
    {"column": "is_valid_timestamp", "timeframes": "1m", "definition": "Whether millisecond timestamps, minute alignment, close time, and any supplied UTC strings are consistent.", "availability": "Validation result."},
    {"column": "is_valid_ohlcv", "timeframes": "1m, 15m", "definition": "Whether prices, volumes, and trade count pass validation; for 15m, also requires 15 valid source candles.", "availability": "Validation result."},
    {"column": "symbol_matches_partition", "timeframes": "1m", "definition": "Whether the source row symbol matches its manifest partition symbol.", "availability": "Validation result."},
    {"column": "is_duplicate_timestamp", "timeframes": "1m", "definition": "Whether the row shares a valid open timestamp with another source row.", "availability": "Validation result."},
    {"column": "is_valid_source_record", "timeframes": "1m", "definition": "Whether the timestamp and OHLCV are valid, the symbol matches, and the timestamp is unique.", "availability": "Validation result; only valid records contribute to features."},
    {"column": "observed_1m_candles", "timeframes": "15m", "definition": "Number of unique expected 1m timestamps observed in the aggregation bucket.", "availability": "Derived aggregation statistic, 0 to 15."},
    {"column": "missing_1m_candles", "timeframes": "15m", "definition": "Number of expected 1m timestamps absent from the aggregation bucket.", "availability": "Derived aggregation statistic, 0 to 15."},
    {"column": "duplicate_1m_rows", "timeframes": "15m", "definition": "Number of rows at duplicated 1m timestamps in the aggregation bucket.", "availability": "Derived aggregation statistic."},
    {"column": "invalid_source_rows", "timeframes": "15m", "definition": "Number of source rows that are invalid, duplicated, or unusable in the aggregation bucket.", "availability": "Derived aggregation statistic."},
    {"column": "aggregation_input_candles", "timeframes": "15m", "definition": "Number of valid, unambiguous 1m rows used to calculate OHLCV.", "availability": "Derived aggregation statistic."},
    {"column": "is_complete", "timeframes": "15m", "definition": "Whether all 15 expected 1m timestamps are present exactly once.", "availability": "Validation result; incomplete buckets are retained and flagged."},
    {"column": "return_1", "timeframes": "1m, 15m", "definition": "Current close / immediately previous contiguous close - 1.", "availability": "At the current candle close; null after a time gap or invalid predecessor."},
    {"column": "log_return_1", "timeframes": "1m, 15m", "definition": "Natural log of current close minus natural log of immediately previous contiguous close.", "availability": "At the current candle close; null after a time gap or invalid predecessor."},
    {"column": "candle_body_ratio", "timeframes": "1m, 15m", "definition": "(Close - open) / (high - low).", "availability": "At the current candle close; null for zero range or invalid candle."},
    {"column": "upper_wick_ratio", "timeframes": "1m, 15m", "definition": "(High - max(open, close)) / (high - low).", "availability": "At the current candle close; null for zero range or invalid candle."},
    {"column": "lower_wick_ratio", "timeframes": "1m, 15m", "definition": "(min(open, close) - low) / (high - low).", "availability": "At the current candle close; null for zero range or invalid candle."},
    {"column": "high_low_range_ratio", "timeframes": "1m, 15m", "definition": "(High - low) / open.", "availability": "At the current candle close; null for nonpositive open or invalid candle."},
    {"column": "volume_change_1", "timeframes": "1m, 15m", "definition": "Current base volume / immediately previous contiguous base volume - 1.", "availability": "At the current candle close; null after a time gap or zero prior volume."},
    {"column": "rolling_volatility_20", "timeframes": "1m, 15m", "definition": "Sample standard deviation (ddof=1) of the last 20 contiguous one-step log returns, including the current return.", "availability": "At the current candle close; requires 20 valid returns."},
    {"column": "rolling_volume_mean_20", "timeframes": "1m, 15m", "definition": "Mean of current and previous 19 valid base-volume observations.", "availability": "At the current candle close; requires 20 valid observations."},
    {"column": "rolling_volume_std_20", "timeframes": "1m, 15m", "definition": "Sample standard deviation (ddof=1) of current and previous 19 valid base-volume observations.", "availability": "At the current candle close; requires 20 valid observations."},
    {"column": "taker_buy_volume_ratio", "timeframes": "1m, 15m", "definition": "Taker-buy base-asset volume / base-asset volume.", "availability": "At the current candle close; null for zero volume or invalid candle."},
]


def iso(ts: pd.Timestamp | datetime) -> str:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def ms_to_iso(value: int) -> str:
    return pd.to_datetime(int(value), unit="ms", utc=True).isoformat()


def to_ms(value: Any) -> int:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return int(stamp.timestamp() * 1000)


def split_for_month(month: str) -> str:
    if "2026-06" <= month <= "2026-10":
        return "DEVELOPMENT"
    if month == "2026-11":
        return "HOLDOUT"
    raise ValueError(f"Month {month} is outside the Phase 2 split boundaries")


def split_for_timestamp(timestamp: Any) -> str | None:
    stamp = pd.Timestamp(timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    if DEV_START_UTC <= stamp < DEV_END_UTC:
        return "DEVELOPMENT"
    if HOLDOUT_START_UTC <= stamp < HOLDOUT_END_UTC:
        return "HOLDOUT"
    return None


def expected_split_bounds(split: str) -> tuple[str, str]:
    if split == "DEVELOPMENT":
        return iso(DEV_START_UTC), iso(DEV_END_UTC)
    if split == "HOLDOUT":
        return iso(HOLDOUT_START_UTC), iso(HOLDOUT_END_UTC)
    raise ValueError(f"Unknown split {split!r}")


def _numeric_series(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data:
        return pd.Series(np.nan, index=data.index, dtype="float64")
    return pd.to_numeric(data[column], errors="coerce").astype("float64")


def _time_column_matches(data: pd.DataFrame, column: str, computed: pd.Series) -> pd.Series:
    if column not in data:
        return pd.Series(True, index=data.index)
    supplied = pd.to_datetime(data[column], utc=True, errors="coerce")
    # Millisecond timestamps are canonical; validate the convenience UTC
    # string only when the source actually supplied one for that row. A
    # non-empty but unparsable value is an invalid timestamp, not a null.
    has_value = data[column].notna() & data[column].astype("string").str.strip().ne("")
    return ~has_value | supplied.eq(computed)


def standardize_1m(raw: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a stable UTC/numeric schema without dropping source rows."""
    missing = [column for column in BASE_COLUMNS if column not in raw and column not in {"symbol", "open_time_utc", "close_time_utc"}]
    if missing:
        raise ValueError(f"Missing required 1m columns: {missing}")
    data = raw.copy()
    count = len(data)
    opens_num = _numeric_series(data, "open_time_ms")
    closes_num = _numeric_series(data, "close_time_ms")
    open_integer = opens_num.notna() & np.isfinite(opens_num) & (opens_num == np.floor(opens_num))
    close_integer = closes_num.notna() & np.isfinite(closes_num) & (closes_num == np.floor(closes_num))
    open_ms = opens_num.where(open_integer, -1).astype("int64")
    close_ms = closes_num.where(close_integer, -1).astype("int64")
    open_utc = pd.to_datetime(opens_num.where(open_integer), unit="ms", utc=True, errors="coerce")
    close_utc = pd.to_datetime(closes_num.where(close_integer), unit="ms", utc=True, errors="coerce")

    data_symbols = data["symbol"].astype("string") if "symbol" in data else pd.Series(symbol, index=data.index, dtype="string")
    symbol_matches = data_symbols.eq(symbol).fillna(False)
    original_order = pd.Series(open_ms, index=data.index)
    non_monotonic = int((original_order.diff() < 0).sum())
    work = pd.DataFrame(index=data.index)
    work["symbol"] = symbol
    work["open_time_ms"] = open_ms
    work["open_time_utc"] = open_utc
    for column in (
        "open", "high", "low", "close", "volume", "quote_asset_volume",
        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume",
    ):
        work[column] = _numeric_series(data, column)
    work["close_time_ms"] = close_ms
    work["close_time_utc"] = close_utc
    raw_trade_count = _numeric_series(data, "number_of_trades")
    integer_trade_count = raw_trade_count.isna() | (raw_trade_count % 1 == 0)
    work["number_of_trades"] = raw_trade_count.where(integer_trade_count).astype("Int64")
    work["ignore"] = data["ignore"].astype("string") if "ignore" in data else pd.Series(pd.NA, index=data.index, dtype="string")

    supplied_time_matches = _time_column_matches(data, "open_time_utc", open_utc)
    supplied_close_matches = _time_column_matches(data, "close_time_utc", close_utc)
    aligned = (open_ms >= 0) & (open_ms % MINUTE_MS == 0)
    close_consistent = (open_ms >= 0) & (close_ms == open_ms + MINUTE_MS - 1)
    valid_time = open_integer & close_integer & aligned & close_consistent & supplied_time_matches & supplied_close_matches

    floats = ["open", "high", "low", "close", "volume", "quote_asset_volume", "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume"]
    finite = pd.Series(True, index=data.index)
    for column in floats:
        finite &= np.isfinite(work[column])
    finite &= raw_trade_count.notna() & np.isfinite(raw_trade_count)
    ohlc_ok = (
        (work["open"] > 0)
        & (work["high"] >= work["open"])
        & (work["high"] >= work["close"])
        & (work["low"] <= work["open"])
        & (work["low"] <= work["close"])
        & (work["high"] >= work["low"])
    )
    volume_ok = (
        (work["volume"] >= 0)
        & (work["quote_asset_volume"] >= 0)
        & (work["taker_buy_base_asset_volume"] >= 0)
        & (work["taker_buy_quote_asset_volume"] >= 0)
        & (work["number_of_trades"] >= 0)
        & (raw_trade_count % 1 == 0)
    ).fillna(False)
    ohlc_ok = ohlc_ok.fillna(False)
    valid_ohlcv = (finite & ohlc_ok & volume_ok).fillna(False)
    duplicate_keys = pd.Series(opens_num.where(open_integer), index=data.index)
    duplicate = (duplicate_keys.notna() & duplicate_keys.duplicated(keep=False)).to_numpy()
    duplicate_extra = int((duplicate_keys.notna() & duplicate_keys.duplicated(keep="first")).sum())
    duplicate_total = int(duplicate.sum())
    work["is_valid_timestamp"] = np.asarray(valid_time, dtype=bool)
    work["is_valid_ohlcv"] = np.asarray(valid_ohlcv, dtype=bool)
    work["symbol_matches_partition"] = np.asarray(symbol_matches, dtype=bool)
    work["is_duplicate_timestamp"] = duplicate
    work["is_valid_source_record"] = work["is_valid_timestamp"] & work["is_valid_ohlcv"] & work["symbol_matches_partition"] & ~work["is_duplicate_timestamp"]
    work = work.sort_values(["open_time_ms"], kind="stable", na_position="last").reset_index(drop=True)

    quality = {
        "symbol": symbol,
        "input_rows": count,
        "invalid_timestamp_rows": int((~valid_time).sum()),
        "timestamp_alignment_errors": int((open_integer & ~pd.Series(aligned, index=data.index)).sum()),
        "invalid_close_time_rows": int((open_integer & close_integer & ~pd.Series(close_consistent, index=data.index)).sum()),
        "symbol_mismatch_rows": int((~symbol_matches).sum()),
        "invalid_ohlc_rows": int((~ohlc_ok | ~finite).sum()),
        "negative_volume_or_trade_rows": int((~volume_ok).sum()),
        "duplicate_timestamp_rows": duplicate_extra,
        "duplicate_rows_in_groups": duplicate_total,
        "non_monotonic_input_rows": non_monotonic,
        "observed_start_utc": open_utc.min().isoformat() if open_utc.notna().any() else "",
        "observed_end_utc": open_utc.max().isoformat() if open_utc.notna().any() else "",
    }
    return work, quality


def _coalesce_missing(missing_ms: np.ndarray, issue_type: str, symbol: str, month: str) -> list[dict[str, Any]]:
    if missing_ms.size == 0:
        return []
    groups: list[dict[str, Any]] = []
    start = previous = int(missing_ms[0])
    count = 1
    for value in missing_ms[1:]:
        current = int(value)
        if current == previous + MINUTE_MS:
            count += 1
        else:
            groups.append({
                "issue_type": issue_type, "symbol": symbol, "month": month,
                "start_utc": ms_to_iso(start), "end_utc": ms_to_iso(previous),
                "missing_minutes": count,
            })
            start, count = current, 1
        previous = current
    groups.append({
        "issue_type": issue_type, "symbol": symbol, "month": month,
        "start_utc": ms_to_iso(start), "end_utc": ms_to_iso(previous),
        "missing_minutes": count,
    })
    return groups


def detect_missing_1m(
    data: pd.DataFrame,
    expected_start_utc: Any,
    expected_end_exclusive_utc: Any,
    symbol: str,
    month: str,
) -> tuple[list[dict[str, Any]], int]:
    start_ms, end_ms = to_ms(expected_start_utc), to_ms(expected_end_exclusive_utc)
    expected = np.arange(start_ms, end_ms, MINUTE_MS, dtype=np.int64)
    observed = data.loc[data["is_valid_timestamp"], "open_time_ms"].to_numpy(dtype=np.int64)
    observed = np.unique(observed[(observed >= start_ms) & (observed < end_ms)])
    missing = np.setdiff1d(expected, observed, assume_unique=True)
    return _coalesce_missing(missing, "missing_1m_interval", symbol, month), int(len(missing))


def aggregate_15m(data: pd.DataFrame, symbol: str, month: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Aggregate observed rows; partial or ambiguous bars remain explicitly incomplete."""
    empty_columns = [
        "symbol", "open_time_ms", "open_time_utc", "close_time_ms", "close_time_utc",
        "open", "high", "low", "close", "volume", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "observed_1m_candles",
        "missing_1m_candles", "duplicate_1m_rows", "invalid_source_rows", "aggregation_input_candles",
        "is_complete", "is_valid_ohlcv",
    ]
    month_start = pd.Timestamp(f"{month}-01T00:00:00Z")
    month_end = month_start + pd.offsets.MonthBegin(1)
    start_ms = max(to_ms(month_start), to_ms(START_UTC))
    end_ms = min(to_ms(month_end), to_ms(END_UTC))
    eligible_time = data["is_valid_timestamp"] & (data["open_time_ms"] >= start_ms) & (data["open_time_ms"] < end_ms)
    frame = data.loc[eligible_time].copy()
    if frame.empty:
        return pd.DataFrame(columns=empty_columns), []
    frame["_bin_ms"] = (frame["open_time_ms"] // FIFTEEN_MINUTES_MS) * FIFTEEN_MINUTES_MS
    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for bin_ms, group in frame.groupby("_bin_ms", sort=True):
        group = group.sort_values("open_time_ms", kind="stable")
        counts = group.groupby("open_time_ms", sort=True).size()
        duplicate_times = set(counts[counts > 1].index.astype("int64"))
        unique_expected = {
            int(value) for value in group["open_time_ms"].unique()
            if int(value) % MINUTE_MS == 0 and int(bin_ms) <= int(value) < int(bin_ms) + FIFTEEN_MINUTES_MS
        }
        expected = set(range(int(bin_ms), int(bin_ms) + FIFTEEN_MINUTES_MS, MINUTE_MS))
        missing = sorted(expected - unique_expected)
        duplicate_rows = int(sum(int(counts.loc[value]) for value in duplicate_times))
        complete = len(unique_expected) == 15 and not missing and duplicate_rows == 0
        unambiguous = group.loc[~group["open_time_ms"].isin(duplicate_times) & group["open_time_ms"].isin(unique_expected)]
        valid_rows = unambiguous.loc[unambiguous["is_valid_ohlcv"] & unambiguous["symbol_matches_partition"]]
        invalid_count = int(len(group) - len(valid_rows))
        row: dict[str, Any] = {
            "symbol": symbol,
            "open_time_ms": int(bin_ms),
            "open_time_utc": pd.to_datetime(int(bin_ms), unit="ms", utc=True),
            "close_time_ms": int(group["close_time_ms"].max()),
            "close_time_utc": pd.to_datetime(int(group["close_time_ms"].max()), unit="ms", utc=True),
            "open": np.nan, "high": np.nan, "low": np.nan, "close": np.nan,
            "volume": np.nan, "quote_asset_volume": np.nan, "number_of_trades": np.nan,
            "taker_buy_base_asset_volume": np.nan, "taker_buy_quote_asset_volume": np.nan,
            "observed_1m_candles": len(unique_expected),
            "missing_1m_candles": 15 - len(unique_expected),
            "duplicate_1m_rows": duplicate_rows,
            "invalid_source_rows": invalid_count,
            "aggregation_input_candles": len(valid_rows),
            "is_complete": bool(complete),
            "is_valid_ohlcv": bool(complete and len(valid_rows) == 15),
        }
        if not valid_rows.empty:
            row.update({
                "open": float(valid_rows.iloc[0]["open"]),
                "high": float(valid_rows["high"].max()),
                "low": float(valid_rows["low"].min()),
                "close": float(valid_rows.iloc[-1]["close"]),
                "volume": float(valid_rows["volume"].sum()),
                "quote_asset_volume": float(valid_rows["quote_asset_volume"].sum()),
                "number_of_trades": int(valid_rows["number_of_trades"].sum()),
                "taker_buy_base_asset_volume": float(valid_rows["taker_buy_base_asset_volume"].sum()),
                "taker_buy_quote_asset_volume": float(valid_rows["taker_buy_quote_asset_volume"].sum()),
            })
        rows.append(row)
        if not row["is_complete"] or not row["is_valid_ohlcv"]:
            issues.append({
                "issue_type": "incomplete_15m_candle" if not row["is_complete"] else "invalid_15m_candle",
                "symbol": symbol, "month": month,
                "start_utc": ms_to_iso(int(bin_ms)), "end_utc": ms_to_iso(int(bin_ms) + FIFTEEN_MINUTES_MS - MINUTE_MS),
                "observed_1m_candles": row["observed_1m_candles"],
                "missing_1m_candles": row["missing_1m_candles"],
                "duplicate_1m_rows": duplicate_rows, "invalid_source_rows": invalid_count,
            })
    return pd.DataFrame(rows, columns=empty_columns), issues


def build_features(data: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Build causal features, timestamped at candle close, with warm-up nulls."""
    interval_ms = MINUTE_MS if timeframe == "1m" else FIFTEEN_MINUTES_MS if timeframe == "15m" else None
    if interval_ms is None:
        raise ValueError("timeframe must be '1m' or '15m'")
    if data.empty:
        return _empty_feature_frame(timeframe)
    frame = data.sort_values("open_time_ms", kind="stable").reset_index(drop=True).copy()
    if timeframe == "1m":
        usable = frame["is_valid_source_record"].fillna(False).astype(bool)
    else:
        usable = frame["is_complete"].fillna(False).astype(bool) & frame["is_valid_ohlcv"].fillna(False).astype(bool)
    times = pd.to_numeric(frame["open_time_ms"], errors="coerce")
    contiguous = times.diff().eq(interval_ms)
    close = pd.to_numeric(frame["close"], errors="coerce").where(usable)
    volume = pd.to_numeric(frame["volume"], errors="coerce").where(usable)
    open_price = pd.to_numeric(frame["open"], errors="coerce").where(usable)
    high = pd.to_numeric(frame["high"], errors="coerce").where(usable)
    low = pd.to_numeric(frame["low"], errors="coerce").where(usable)
    prior_close = close.shift(1)
    prior_volume = volume.shift(1)
    valid_return = usable & usable.shift(1, fill_value=False) & contiguous
    returns = (close / prior_close - 1).where(valid_return)
    log_returns = (np.log(close.where(close > 0)) - np.log(prior_close.where(prior_close > 0))).where(valid_return)
    range_value = high - low
    ratio_range = range_value.where(usable & (range_value > 0))

    out = frame.copy()
    out["feature_time_utc"] = pd.to_datetime(out["close_time_ms"], unit="ms", utc=True, errors="coerce")
    out["return_1"] = returns.astype("float64")
    out["log_return_1"] = log_returns.astype("float64")
    out["candle_body_ratio"] = ((close - open_price) / ratio_range).astype("float64")
    out["upper_wick_ratio"] = ((high - np.fmax(open_price, close)) / ratio_range).astype("float64")
    out["lower_wick_ratio"] = ((np.fmin(open_price, close) - low) / ratio_range).astype("float64")
    out["high_low_range_ratio"] = (range_value / open_price.where(open_price > 0)).astype("float64")
    out["volume_change_1"] = (volume / prior_volume.where(prior_volume != 0) - 1).where(valid_return).astype("float64")
    out["rolling_volatility_20"] = log_returns.rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).std(ddof=1).astype("float64")
    out["rolling_volume_mean_20"] = volume.rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean().astype("float64")
    out["rolling_volume_std_20"] = volume.rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).std(ddof=1).astype("float64")
    taker = pd.to_numeric(frame["taker_buy_base_asset_volume"], errors="coerce").where(usable)
    out["taker_buy_volume_ratio"] = (taker / volume.where(volume != 0)).astype("float64")
    return out


def _empty_feature_frame(timeframe: str) -> pd.DataFrame:
    columns = [
        "symbol", "open_time_ms", "open_time_utc", "close_time_ms", "close_time_utc",
        "open", "high", "low", "close", "volume", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "feature_time_utc", *FEATURE_COLUMNS,
    ]
    if timeframe == "1m":
        columns.extend(["is_valid_timestamp", "is_valid_ohlcv", "symbol_matches_partition", "is_duplicate_timestamp", "is_valid_source_record"])
    else:
        columns.extend(["observed_1m_candles", "missing_1m_candles", "duplicate_1m_rows", "invalid_source_rows", "aggregation_input_candles", "is_complete", "is_valid_ohlcv"])
    return pd.DataFrame(columns=list(dict.fromkeys(columns)))


def _feature_input_15m(candles: pd.DataFrame) -> pd.DataFrame:
    return candles.loc[candles["is_complete"] & candles["is_valid_ohlcv"]].copy()


def output_paths(root: Path, split: str, symbol: str, month: str) -> dict[str, Path]:
    base = root / "data/processed/phase2"
    partition = Path(f"split={split}") / f"symbol={symbol}" / "year=2026" / f"month={month[-2:]}"
    return {
        "candles_15m": base / "candles_15m" / partition / f"{symbol}-15m-{month}.parquet",
        "features_1m": base / "features_1m" / partition / f"{symbol}-1m-features-{month}.parquet",
        "features_15m": base / "features_15m" / partition / f"{symbol}-15m-features-{month}.parquet",
    }


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.unlink(missing_ok=True)
    frame.to_parquet(temp, index=False, compression="zstd", engine="pyarrow")
    os.replace(temp, path)


def write_marker(path: Path, payload: dict[str, Any]) -> None:
    marker = Path(str(path) + ".phase2.json")
    temp = Path(str(marker) + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temp, marker)


def outputs_are_complete(paths: dict[str, Path], fingerprint: str) -> bool:
    for path in paths.values():
        if not path.is_file():
            return False
        marker = Path(str(path) + ".phase2.json")
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if data.get("version") != VERSION or data.get("source_fingerprint") != fingerprint:
            return False
    return True


class ProgressDB:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS partition_progress ("
            "symbol TEXT NOT NULL, month TEXT NOT NULL, status TEXT NOT NULL, "
            "source_fingerprint TEXT, payload_json TEXT NOT NULL, updated_at TEXT NOT NULL, "
            "PRIMARY KEY(symbol, month))"
        )
        self.conn.commit()

    def get_all(self) -> dict[tuple[str, str], dict[str, Any]]:
        rows = self.conn.execute("SELECT symbol, month, status, source_fingerprint, payload_json, updated_at FROM partition_progress").fetchall()
        return {
            (row[0], row[1]): {
                "symbol": row[0], "month": row[1], "status": row[2],
                "source_fingerprint": row[3], **json.loads(row[4]), "updated_at": row[5],
            }
            for row in rows
        }

    def get_one(self, symbol: str, month: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT symbol, month, status, source_fingerprint, payload_json, updated_at "
            "FROM partition_progress WHERE symbol=? AND month=?", (symbol, month),
        ).fetchone()
        if not row:
            return None
        return {
            "symbol": row[0], "month": row[1], "status": row[2],
            "source_fingerprint": row[3], **json.loads(row[4]), "updated_at": row[5],
        }

    def put(self, symbol: str, month: str, status: str, fingerprint: str | None, payload: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO partition_progress(symbol,month,status,source_fingerprint,payload_json,updated_at) "
            "VALUES(?,?,?,?,?,?) ON CONFLICT(symbol,month) DO UPDATE SET "
            "status=excluded.status,source_fingerprint=excluded.source_fingerprint,"
            "payload_json=excluded.payload_json,updated_at=excluded.updated_at",
            (symbol, month, status, fingerprint, json.dumps(payload, default=str), datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def source_fingerprint(path: Path, archive_sha256: str) -> str:
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}:{archive_sha256}"


def _read_phase1_inputs(root: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    manifest_path = root / "reports/phase1/download_manifest.csv"
    quality_path = root / "reports/phase1/data_quality.csv"
    if not manifest_path.is_file() or not quality_path.is_file():
        raise FileNotFoundError("Phase 1 download_manifest.csv and data_quality.csv are required")
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    quality_frame = pd.read_csv(quality_path, keep_default_na=False)
    quality = {(str(row.symbol), str(row.month)): row._asdict() for row in quality_frame.itertuples(index=False)}
    return manifest, quality


def source_path_for(root: Path, symbol: str, month: str) -> Path:
    return root / "data/raw/binance_usdm/parquet/klines_1m" / f"symbol={symbol}" / "year=2026" / f"month={month[-2:]}" / f"{symbol}-1m-{month}.parquet"


def _bounds_from_quality(quality: dict[str, Any], month: str) -> tuple[str, str]:
    if quality.get("expected_start_utc") and quality.get("expected_end_exclusive_utc"):
        return str(quality["expected_start_utc"]), str(quality["expected_end_exclusive_utc"])
    start = pd.Timestamp(f"{month}-01T00:00:00Z")
    end = start + pd.offsets.MonthBegin(1)
    return iso(start), iso(end)


def _source_fingerprint_matches(db_row: dict[str, Any] | None, fingerprint: str, paths: dict[str, Path]) -> bool:
    return bool(
        db_row
        and db_row.get("status") == "complete"
        and db_row.get("source_fingerprint") == fingerprint
        and outputs_are_complete(paths, fingerprint)
    )


def _estimate_missing_15m(expected_start: Any, expected_end: Any, present_bins: set[int], symbol: str, month: str) -> list[dict[str, Any]]:
    start, end = to_ms(expected_start), to_ms(expected_end)
    first = ((start + FIFTEEN_MINUTES_MS - 1) // FIFTEEN_MINUTES_MS) * FIFTEEN_MINUTES_MS
    issues: list[dict[str, Any]] = []
    for bin_ms in range(first, end - FIFTEEN_MINUTES_MS + 1, FIFTEEN_MINUTES_MS):
        if bin_ms not in present_bins:
            issues.append({
                "issue_type": "missing_15m_candle", "symbol": symbol, "month": month,
                "start_utc": ms_to_iso(bin_ms), "end_utc": ms_to_iso(bin_ms + FIFTEEN_MINUTES_MS - MINUTE_MS),
                "observed_1m_candles": 0, "missing_1m_candles": 15,
                "duplicate_1m_rows": 0, "invalid_source_rows": 0,
            })
    return issues


def _prepare_one(
    root: Path,
    symbol: str,
    month: str,
    source: Path,
    archive_sha256: str,
    expected_quality: dict[str, Any],
    carry_1m: pd.DataFrame,
    carry_15m: pd.DataFrame,
    db: ProgressDB,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    started = time.perf_counter()
    split = split_for_month(month)
    paths = output_paths(root, split, symbol, month)
    fingerprint = source_fingerprint(source, archive_sha256)
    previous = db.get_one(symbol, month)
    if _source_fingerprint_matches(previous, fingerprint, paths):
        # Reuse the committed outputs and recover the rolling context from their
        # tails. This keeps restarts from reprocessing every completed month.
        # Read the individual file directly; dataset discovery would also infer
        # Hive partition columns from the parent directories and can conflict
        # with the explicit symbol column stored inside the Parquet file.
        features_1m = pq.ParquetFile(paths["features_1m"]).read().to_pandas()
        candles_15m = pq.ParquetFile(paths["candles_15m"]).read().to_pandas()
        carry_1m = features_1m.tail(ROLLING_WINDOW).copy()
        carry_15m = _feature_input_15m(candles_15m).tail(ROLLING_WINDOW).copy()
        payload = {
            key: value for key, value in previous.items()
            if key not in {"symbol", "month", "status", "source_fingerprint", "updated_at"}
        }
        payload["last_run_seconds"] = time.perf_counter() - started
        payload["last_run_action"] = "reused"
        db.put(symbol, month, "complete", fingerprint, payload)
        logger.info("Reused committed Phase 2 outputs for %s %s", symbol, month)
        return carry_1m, carry_15m, payload

    raw = pd.read_parquet(source, engine="pyarrow")
    standardized, row_quality = standardize_1m(raw, symbol)
    start_utc, end_utc = _bounds_from_quality(expected_quality, month)
    minute_gaps, missing_minutes = detect_missing_1m(standardized, start_utc, end_utc, symbol, month)
    outside = standardized["open_time_ms"].between(to_ms(start_utc), to_ms(end_utc), inclusive="left") == False
    out_of_scope = (standardized["open_time_ms"] < to_ms(START_UTC)) | (standardized["open_time_ms"] >= to_ms(END_UTC))
    in_partition = standardized["is_valid_timestamp"] & standardized["open_time_ms"].between(
        to_ms(start_utc), to_ms(end_utc), inclusive="left"
    )
    partition_rows = standardized.loc[in_partition | ~standardized["is_valid_timestamp"]].copy()
    quality = {
        **row_quality,
        "month": month,
        "split": split,
        "expected_start_utc": start_utc,
        "expected_end_exclusive_utc": end_utc,
        "source_rows_outside_expected_lifecycle": int(outside.sum()),
        "source_rows_outside_phase2_period": int(out_of_scope.sum()),
        "missing_1m_minutes": missing_minutes,
        "incomplete_15m_candles": 0,
        "invalid_15m_candles": 0,
        "features_1m_rows": 0,
        "candles_15m_rows": 0,
        "complete_15m_candles": 0,
        "features_15m_rows": 0,
    }
    candles_15m, incomplete_issues = aggregate_15m(partition_rows, symbol, month)
    present_bins = set(candles_15m["open_time_ms"].astype("int64")) if not candles_15m.empty else set()
    missing_15m = _estimate_missing_15m(start_utc, end_utc, present_bins, symbol, month)
    quality["candles_15m_rows"] = len(candles_15m)
    quality["complete_15m_candles"] = int(candles_15m["is_complete"].sum()) if not candles_15m.empty else 0
    quality["invalid_15m_candles"] = int((~candles_15m["is_valid_ohlcv"]).sum()) if not candles_15m.empty else 0
    quality["incomplete_15m_candles"] = int((~candles_15m["is_complete"]).sum()) if not candles_15m.empty else 0
    issues = minute_gaps + incomplete_issues + missing_15m

    current_1m_context = pd.concat([carry_1m, partition_rows], ignore_index=True) if not carry_1m.empty else partition_rows.copy()
    if current_1m_context.empty:
        feature_1m = _empty_feature_frame("1m")
    else:
        current_1m_context["_phase2_current_partition"] = [False] * len(carry_1m) + [True] * len(partition_rows)
        feature_1m_all = build_features(current_1m_context, "1m")
        feature_1m = feature_1m_all.loc[feature_1m_all["_phase2_current_partition"]].drop(columns="_phase2_current_partition").copy()
    quality["features_1m_rows"] = len(feature_1m)

    current_15m_usable = _feature_input_15m(candles_15m)
    current_15m_context = pd.concat([carry_15m, current_15m_usable], ignore_index=True) if not carry_15m.empty else current_15m_usable.copy()
    if current_15m_context.empty:
        feature_15m = _empty_feature_frame("15m")
    else:
        current_15m_context["_phase2_current_partition"] = [False] * len(carry_15m) + [True] * len(current_15m_usable)
        feature_15m_all = build_features(current_15m_context, "15m")
        feature_15m = feature_15m_all.loc[feature_15m_all["_phase2_current_partition"]].drop(columns="_phase2_current_partition").copy()
    quality["features_15m_rows"] = len(feature_15m)

    expected_output_rows = {
        "candles_15m": len(candles_15m),
        "features_1m": len(feature_1m),
        "features_15m": len(feature_15m),
    }
    cached = _source_fingerprint_matches(previous, fingerprint, paths)
    if not cached:
        frames = {"candles_15m": candles_15m, "features_1m": feature_1m, "features_15m": feature_15m}
        temps: dict[str, Path] = {}
        try:
            for name, frame in frames.items():
                path = paths[name]
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = Path(str(path) + ".tmp")
                temp.unlink(missing_ok=True)
                frame.to_parquet(temp, index=False, compression="zstd", engine="pyarrow")
                temps[name] = temp
            # Every temporary Parquet is complete before any final path is replaced.
            # Invalidate the commit markers so interruption cannot make a mixed
            # set of old and new files look like one completed partition.
            for path in paths.values():
                Path(str(path) + ".phase2.json").unlink(missing_ok=True)
            for name, temp in temps.items():
                os.replace(temp, paths[name])
            for path in paths.values():
                write_marker(path, {"version": VERSION, "source_fingerprint": fingerprint, "symbol": symbol, "month": month, "split": split})
        except Exception:
            for temp in temps.values():
                temp.unlink(missing_ok=True)
            raise

    output_bytes = sum(path.stat().st_size for path in paths.values() if path.is_file())
    seconds = time.perf_counter() - started
    prior_elapsed = float(previous.get("total_seconds", 0)) if cached and previous else 0.0
    payload = {
        "source_path": str(source),
        "source_bytes": source.stat().st_size,
        "archive_sha256": archive_sha256,
        "output_paths": {name: str(path) for name, path in paths.items()},
        "source_rows": len(standardized),
        "output_rows": expected_output_rows,
        "output_bytes": output_bytes,
        "quality": quality,
        "issues": issues,
        "total_seconds": prior_elapsed if cached else seconds,
        "last_run_seconds": seconds,
        "last_run_action": "reused" if cached else "written",
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    db.put(symbol, month, "complete", fingerprint, payload)
    if cached:
        logger.debug("Reused verified Phase 2 outputs for %s %s", symbol, month)
    else:
        logger.info("Prepared %s %s (%s rows, %.2fs)", symbol, month, f"{len(standardized):,}", seconds)

    tail_1m = partition_rows.tail(ROLLING_WINDOW).copy()
    tail_15m = current_15m_usable.tail(ROLLING_WINDOW).copy()
    return tail_1m, tail_15m, payload


def _peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage * 1024)


def _write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _write_atomic_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    pd.DataFrame(rows, columns=columns).to_csv(temp, index=False)
    os.replace(temp, path)


def _logging(root: Path) -> logging.Logger:
    report_dir = root / "reports/phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase2_prepare")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(report_dir / "processing.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def _manifest_rows(root: Path, source_manifest: pd.DataFrame, progress: dict[tuple[str, str], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dev: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []
    for row in source_manifest.sort_values(["symbol", "month"]).to_dict("records"):
        symbol, month = str(row["symbol"]), str(row["month"])
        split = split_for_month(month)
        split_start, split_end = expected_split_bounds(split)
        input_path = source_path_for(root, symbol, month)
        state = progress.get((symbol, month), {})
        state_status = str(state.get("status", ""))
        available = input_path.is_file() and str(row.get("zip_status")) == "verified" and str(row.get("conversion_status")) in {"converted", "verified_existing"}
        quality = state.get("quality", {})
        outputs = state.get("output_paths", {})
        output_rows = state.get("output_rows", {})
        for dataset in OUTPUT_DATASETS:
            if dataset == "canonical_1m":
                path = input_path if available else None
                status = "complete" if available else "unavailable"
                nrows = int(state.get("source_rows", row.get("parquet_rows") or 0)) if available else 0
            else:
                path = Path(outputs[dataset]) if outputs.get(dataset) else None
                if state_status == "complete" and path and path.is_file():
                    status = "complete"
                    nrows = int(output_rows.get(dataset, 0))
                elif not available:
                    status = "unavailable"
                    nrows = 0
                elif state_status == "failed":
                    status = "failed"
                    nrows = 0
                else:
                    status = "pending"
                    nrows = 0
            item = {
                "split": split,
                "split_start_utc": split_start,
                "split_end_exclusive_utc": split_end,
                "dataset": dataset,
                "symbol": symbol,
                "month": month,
                "partition_start_utc": f"{month}-01T00:00:00+00:00",
                "source_path": str(input_path),
                "path": str(path) if path else "",
                "status": status,
                "rows": nrows,
                "observed_start_utc": quality.get("observed_start_utc", ""),
                "observed_end_utc": quality.get("observed_end_utc", ""),
                "missing_1m_minutes": int(quality.get("missing_1m_minutes", 0)),
                "incomplete_15m_candles": int(quality.get("incomplete_15m_candles", 0)),
                "source_sha256": str(row.get("sha256", "")),
            }
            (dev if split == "DEVELOPMENT" else holdout).append(item)
    return dev, holdout


def _report(root: Path, source_manifest: pd.DataFrame, progress: dict[tuple[str, str], dict[str, Any]], run_info: dict[str, Any]) -> dict[str, Any]:
    report_dir = root / "reports/phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    dev_manifest, holdout_manifest = _manifest_rows(root, source_manifest, progress)
    manifest_columns = [
        "split", "split_start_utc", "split_end_exclusive_utc", "dataset", "symbol", "month",
        "partition_start_utc", "source_path", "path", "status", "rows", "observed_start_utc",
        "observed_end_utc", "missing_1m_minutes", "incomplete_15m_candles", "source_sha256",
    ]
    _write_atomic_csv(report_dir / "development_manifest.csv", dev_manifest, manifest_columns)
    _write_atomic_csv(report_dir / "holdout_manifest.csv", holdout_manifest, manifest_columns)

    quality_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    for state in progress.values():
        quality = state.get("quality", {})
        if quality:
            quality_rows.append({key: value for key, value in quality.items() if not isinstance(value, (list, dict))})
        issue_rows.extend(state.get("issues", []))
        timing_rows.append({
            "symbol": state.get("symbol", ""), "month": state.get("month", ""),
            "status": state.get("status", ""), "last_run_action": state.get("last_run_action", ""),
            "last_run_seconds": state.get("last_run_seconds", 0),
            "total_seconds": state.get("total_seconds", 0),
            "source_bytes": state.get("source_bytes", 0), "output_bytes": state.get("output_bytes", 0),
            "peak_rss_bytes": state.get("peak_rss_bytes", 0), "error": state.get("error", ""),
        })

    complete_states = [state for state in progress.values() if state.get("status") == "complete"]
    unavailable = int((source_manifest["download_status"] == "unavailable").sum())
    failed = sum(state.get("status") == "failed" for state in progress.values())
    pending = len(source_manifest) - len(complete_states) - unavailable - failed
    split_rows: list[dict[str, Any]] = []
    symbol_stats: list[dict[str, Any]] = []
    for split, manifest_rows in (("DEVELOPMENT", dev_manifest), ("HOLDOUT", holdout_manifest)):
        split_progress = [state for state in complete_states if state.get("quality", {}).get("split") == split]
        symbols = sorted({state.get("symbol", "") for state in split_progress})
        split_rows.append({
            "split": split,
            "start_utc_inclusive": expected_split_bounds(split)[0],
            "end_utc_exclusive": expected_split_bounds(split)[1],
            "symbols_with_prepared_data": len(symbols),
            "available_symbol_month_partitions": len(split_progress),
            "canonical_1m_rows": sum(int(state.get("source_rows", 0)) for state in split_progress),
            "candidate_15m_candles": sum(int(state.get("output_rows", {}).get("candles_15m", 0)) for state in split_progress),
            "complete_15m_candles": sum(int(state.get("quality", {}).get("complete_15m_candles", 0)) for state in split_progress),
            "features_1m_rows": sum(int(state.get("output_rows", {}).get("features_1m", 0)) for state in split_progress),
            "features_15m_rows": sum(int(state.get("output_rows", {}).get("features_15m", 0)) for state in split_progress),
            "missing_1m_minutes": sum(int(state.get("quality", {}).get("missing_1m_minutes", 0)) for state in split_progress),
            "incomplete_15m_candles": sum(int(state.get("quality", {}).get("incomplete_15m_candles", 0)) for state in split_progress),
            "unavailable_symbol_months": sum(1 for row in manifest_rows if row["dataset"] == "canonical_1m" and row["status"] == "unavailable"),
        })
    for state in complete_states:
        quality = state.get("quality", {})
        symbol_stats.append({
            "split": quality.get("split", ""), "symbol": state.get("symbol", ""), "month": state.get("month", ""),
            "canonical_1m_rows": state.get("source_rows", 0),
            "candidate_15m_candles": state.get("output_rows", {}).get("candles_15m", 0),
            "complete_15m_candles": quality.get("complete_15m_candles", 0),
            "features_1m_rows": state.get("output_rows", {}).get("features_1m", 0),
            "features_15m_rows": state.get("output_rows", {}).get("features_15m", 0),
            "missing_1m_minutes": quality.get("missing_1m_minutes", 0),
            "incomplete_15m_candles": quality.get("incomplete_15m_candles", 0),
            "duplicate_timestamp_rows": quality.get("duplicate_timestamp_rows", 0),
            "invalid_timestamp_rows": quality.get("invalid_timestamp_rows", 0),
            "invalid_ohlc_rows": quality.get("invalid_ohlc_rows", 0),
            "negative_volume_or_trade_rows": quality.get("negative_volume_or_trade_rows", 0),
            "source_rows_outside_expected_lifecycle": quality.get("source_rows_outside_expected_lifecycle", 0),
            "observed_start_utc": quality.get("observed_start_utc", ""),
            "observed_end_utc": quality.get("observed_end_utc", ""),
        })

    for filepath, rows in (
        (report_dir / "quality_by_partition.csv", quality_rows),
        (report_dir / "missing_incomplete_candles.csv", issue_rows),
        (report_dir / "processing_metrics.csv", timing_rows),
        (report_dir / "symbol_statistics.csv", symbol_stats),
    ):
        _write_atomic_csv(filepath, rows)

    summary = {
        "status": "completed_with_failures" if failed else "completed_with_unavailable_inputs" if unavailable else "completed",
        "pipeline_version": VERSION,
        "period_start_utc_inclusive": iso(START_UTC),
        "period_end_utc_exclusive": iso(END_UTC),
        "development_start_utc_inclusive": iso(DEV_START_UTC),
        "development_end_utc_exclusive": iso(DEV_END_UTC),
        "holdout_start_utc_inclusive": iso(HOLDOUT_START_UTC),
        "holdout_end_utc_exclusive": iso(HOLDOUT_END_UTC),
        "source_symbol_month_tasks": len(source_manifest),
        "prepared_symbol_month_partitions": len(complete_states),
        "unavailable_source_partitions": unavailable,
        "failed_source_partitions": int(failed),
        "pending_source_partitions": int(pending),
        "symbols_in_development": split_rows[0]["symbols_with_prepared_data"],
        "symbols_in_holdout": split_rows[1]["symbols_with_prepared_data"],
        "canonical_1m_rows_processed": sum(int(state.get("source_rows", 0)) for state in complete_states),
        "candidate_15m_candles": sum(int(state.get("output_rows", {}).get("candles_15m", 0)) for state in complete_states),
        "complete_15m_candles": sum(int(state.get("quality", {}).get("complete_15m_candles", 0)) for state in complete_states),
        "features_1m_rows": sum(int(state.get("output_rows", {}).get("features_1m", 0)) for state in complete_states),
        "features_15m_rows": sum(int(state.get("output_rows", {}).get("features_15m", 0)) for state in complete_states),
        "missing_1m_minutes": sum(int(state.get("quality", {}).get("missing_1m_minutes", 0)) for state in complete_states),
        "incomplete_15m_candles": sum(int(state.get("quality", {}).get("incomplete_15m_candles", 0)) for state in complete_states),
        "duplicate_timestamp_rows": sum(int(state.get("quality", {}).get("duplicate_timestamp_rows", 0)) for state in complete_states),
        "invalid_timestamp_rows": sum(int(state.get("quality", {}).get("invalid_timestamp_rows", 0)) for state in complete_states),
        "invalid_ohlc_rows": sum(int(state.get("quality", {}).get("invalid_ohlc_rows", 0)) for state in complete_states),
        "negative_volume_or_trade_rows": sum(int(state.get("quality", {}).get("negative_volume_or_trade_rows", 0)) for state in complete_states),
        "source_rows_outside_expected_lifecycle": sum(int(state.get("quality", {}).get("source_rows_outside_expected_lifecycle", 0)) for state in complete_states),
        "holdout_used_in_development_feature_fitting": False,
        "normalization_or_learned_preprocessing": "none",
        "started_at_utc": run_info.get("started_at_utc", ""),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - float(run_info.get("started_monotonic", time.perf_counter())), 3),
        "output_bytes": sum(int(state.get("output_bytes", 0)) for state in complete_states),
        "peak_rss_bytes": max([int(state.get("peak_rss_bytes", 0)) for state in complete_states] or [0]),
        "disk_free_bytes_at_start": int(run_info.get("disk_free_bytes_at_start", 0)),
        "disk_free_bytes_at_report": shutil.disk_usage(root).free,
        "reports_directory": str(report_dir),
    }
    _write_atomic_json(report_dir / "summary.json", summary)
    _write_atomic_json(report_dir / "resource_usage.json", {
        "elapsed_seconds": summary["elapsed_seconds"],
        "peak_rss_bytes": summary["peak_rss_bytes"],
        "disk_free_bytes_at_start": summary["disk_free_bytes_at_start"],
        "disk_free_bytes_at_report": summary["disk_free_bytes_at_report"],
        "phase2_output_bytes": summary["output_bytes"],
        "source_parquet_bytes": sum(int(state.get("source_bytes", 0)) for state in complete_states),
        "processing_metrics_csv": "processing_metrics.csv",
    })

    samples: list[pd.DataFrame] = []
    for state in complete_states[:3]:
        outputs = state.get("output_paths", {})
        for dataset in ("candles_15m", "features_1m", "features_15m"):
            path = Path(outputs.get(dataset, "")) if outputs.get(dataset) else None
            if path and path.is_file():
                sample = pd.read_parquet(path).head(5)
                sample.insert(0, "dataset", dataset)
                samples.append(sample)
    sample_df = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame(columns=["dataset", "symbol", "open_time_utc"])
    for column in sample_df.columns:
        if isinstance(sample_df[column].dtype, pd.DatetimeTZDtype):
            sample_df[column] = sample_df[column].astype(str)
    summary_df = pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()])
    split_df = pd.DataFrame(split_rows)
    issue_df = pd.DataFrame(issue_rows)
    feature_df = pd.DataFrame(FEATURE_DEFINITIONS)
    time_stats = pd.DataFrame([
        {"split": split["split"], "timeframe": timeframe, "rows": split[count_key], "symbols": split["symbols_with_prepared_data"]}
        for split in split_rows
        for timeframe, count_key in (("1m canonical", "canonical_1m_rows"), ("15m candidate candles", "candidate_15m_candles"), ("15m complete candles", "complete_15m_candles"), ("1m features", "features_1m_rows"), ("15m features", "features_15m_rows"))
    ])
    report_path = report_dir / "preparation_summary.xlsx"
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Overall summary", index=False)
        pd.DataFrame(symbol_stats).to_excel(writer, sheet_name="Symbol coverage", index=False)
        time_stats.to_excel(writer, sheet_name="Timeframe statistics", index=False)
        feature_df.to_excel(writer, sheet_name="Feature descriptions", index=False)
        issue_df.to_excel(writer, sheet_name="Missing incomplete data", index=False)
        split_df.to_excel(writer, sheet_name="Development vs holdout", index=False)
        sample_df.to_excel(writer, sheet_name="Representative samples", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    return summary


def _prepare_symbol_worker(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Process one symbol's chronological months in an isolated worker process.

    Preserves exact month-to-month rolling carry and returns records for the
    coordinator process to commit atomically to ProgressDB.
    """
    import os as _os

    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _os.environ[env_key] = "1"
    root = Path(task["root"])
    symbol = str(task["symbol"])
    rows = task["rows"]
    source_quality_map = task["source_quality"]
    report_dir = root / "reports/phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"phase2_worker_{symbol}")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())

    class _RecordingDB:
        def __init__(self):
            self.records: list[dict[str, Any]] = []

        def get(self, _symbol: str, _month: str):
            return None

        def put(self, sym: str, month: str, status: str, fingerprint: str | None, payload: dict[str, Any]) -> None:
            self.records.append({
                "symbol": sym, "month": month, "status": status,
                "fingerprint": fingerprint, "payload": payload,
            })

    recorder = _RecordingDB()
    carry_1m = pd.DataFrame()
    carry_15m = pd.DataFrame()
    last_month_number: int | None = None
    for row in sorted(rows, key=lambda item: item["month"]):
        month = str(row["month"])
        month_number = int(month[-2:])
        if last_month_number is not None and month_number != last_month_number + 1:
            carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
        source = source_path_for(root, symbol, month)
        if str(row.get("download_status")) == "unavailable" or not source.is_file():
            recorder.put(symbol, month, "unavailable", None, {
                "source_path": str(source), "error": str(row.get("error", "Source Parquet partition unavailable")),
            })
            carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
            last_month_number = month_number
            continue
        if str(row.get("conversion_status")) not in {"converted", "verified_existing"}:
            error = f"Phase 1 conversion_status={row.get('conversion_status')}"
            recorder.put(symbol, month, "failed", None, {"source_path": str(source), "error": error})
            carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
            last_month_number = month_number
            continue
        phase1_q = source_quality_map.get(month, {})
        try:
            carry_1m, carry_15m, _state = _prepare_one(
                root, symbol, month, source, str(row.get("sha256", "")),
                phase1_q, carry_1m, carry_15m, recorder, logger,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            recorder.put(symbol, month, "failed", None, {"source_path": str(source), "error": error})
            carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
        last_month_number = month_number
    return recorder.records


def run_pipeline(root: Path, workers: int = 1) -> dict[str, Any]:
    root = root.resolve()
    report_dir = root / "reports/phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    write_manual_guide(root)
    logger = _logging(root)
    lock_path = report_dir / "pipeline.lock"
    lock_stream = lock_path.open("a+")
    try:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("A Phase 2 run already holds the processing lock") from exc

    source_manifest, source_quality = _read_phase1_inputs(root)
    started_at = datetime.now(timezone.utc).isoformat()
    run_info = {
        "started_at_utc": started_at,
        "started_monotonic": time.perf_counter(),
        "disk_free_bytes_at_start": shutil.disk_usage(root).free,
        "workers": max(1, int(workers)),
    }
    _write_atomic_json(report_dir / "run_info.json", {key: value for key, value in run_info.items() if key != "started_monotonic"})
    progress_db = ProgressDB(report_dir / "progress.sqlite")
    progress = progress_db.get_all()
    logger.info("Phase 2 run started: %d Phase 1 symbol-month tasks (workers=%d)", len(source_manifest), max(1, int(workers)))
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for row in source_manifest.to_dict("records"):
        by_symbol.setdefault(str(row["symbol"]), []).append(row)
    try:
        sorted_symbols = sorted(by_symbol)
        if int(workers) > 1 and len(sorted_symbols) > 1:
            import concurrent.futures
            import multiprocessing

            # Skip symbols whose every month is already up-to-date in ProgressDB + on disk.
            pending_symbols: list[str] = []
            for sym in sorted_symbols:
                sym_rows = sorted(by_symbol[sym], key=lambda item: item["month"])
                all_done = True
                for row in sym_rows:
                    month = str(row["month"])
                    if str(row.get("download_status")) == "unavailable":
                        continue
                    source = source_path_for(root, sym, month)
                    if not source.is_file():
                        continue
                    fp = source_fingerprint(source, str(row.get("sha256", "")))
                    paths = output_paths(root, split_for_month(month), sym, month)
                    if not _source_fingerprint_matches(progress.get((sym, month)), fp, paths):
                        all_done = False
                        break
                if not all_done:
                    pending_symbols.append(sym)
            logger.info(
                "Phase 2 parallel execution: %d/%d symbols need processing with %d workers.",
                len(pending_symbols), len(sorted_symbols), min(int(workers), max(1, len(pending_symbols))),
            )
            if pending_symbols:
                tasks = [
                    {
                        "root": str(root),
                        "symbol": sym,
                        "rows": by_symbol[sym],
                        "source_quality": {
                            m: q for (s, m), q in source_quality.items() if s == sym
                        },
                    }
                    for sym in pending_symbols
                ]
                ctx = multiprocessing.get_context("spawn")
                max_w = min(int(workers), len(tasks))
                with concurrent.futures.ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool:
                    future_map = {pool.submit(_prepare_symbol_worker, task): task["symbol"] for task in tasks}
                    for idx, future in enumerate(concurrent.futures.as_completed(future_map), start=1):
                        sym = future_map[future]
                        records = future.result()
                        for rec in records:
                            progress_db.put(rec["symbol"], rec["month"], rec["status"], rec["fingerprint"], rec["payload"])
                            progress[(rec["symbol"], rec["month"])] = {
                                "symbol": rec["symbol"], "month": rec["month"], "status": rec["status"], **rec["payload"],
                            }
                        if idx == 1 or idx % 25 == 0 or idx == len(tasks):
                            logger.info("Phase 2 progress: %d/%d symbols complete (latest=%s)", idx, len(tasks), sym)
        else:
            for symbol in sorted_symbols:
                carry_1m = pd.DataFrame()
                carry_15m = pd.DataFrame()
                last_month_number: int | None = None
                for row in sorted(by_symbol[symbol], key=lambda item: item["month"]):
                    month = str(row["month"])
                    month_number = int(month[-2:])
                    if last_month_number is not None and month_number != last_month_number + 1:
                        carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
                    source = source_path_for(root, symbol, month)
                    if str(row.get("download_status")) == "unavailable" or not source.is_file():
                        progress_db.put(symbol, month, "unavailable", None, {
                            "source_path": str(source), "error": str(row.get("error", "Source Parquet partition unavailable")),
                        })
                        carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
                        last_month_number = month_number
                        continue
                    if str(row.get("conversion_status")) not in {"converted", "verified_existing"}:
                        error = f"Phase 1 conversion_status={row.get('conversion_status')}"
                        progress_db.put(symbol, month, "failed", None, {"source_path": str(source), "error": error})
                        carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
                        last_month_number = month_number
                        logger.error("Skipping %s %s: %s", symbol, month, error)
                        continue
                    phase1_q = source_quality.get((symbol, month), {})
                    try:
                        carry_1m, carry_15m, state = _prepare_one(
                            root, symbol, month, source, str(row.get("sha256", "")),
                            phase1_q, carry_1m, carry_15m, progress_db, logger,
                        )
                        progress[(symbol, month)] = {"symbol": symbol, "month": month, "status": "complete", **state}
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        progress_db.put(symbol, month, "failed", None, {"source_path": str(source), "error": error})
                        progress[(symbol, month)] = {"symbol": symbol, "month": month, "status": "failed", "error": error}
                        carry_1m, carry_15m = pd.DataFrame(), pd.DataFrame()
                        logger.exception("Failed %s %s", symbol, month)
                    last_month_number = month_number
        progress = progress_db.get_all()
        summary = _report(root, source_manifest, progress, run_info)
        logger.info("Phase 2 run ended with status %s", summary["status"])
        return summary
    finally:
        progress_db.close()
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        lock_stream.close()


def _feature_dictionary_csv(root: Path) -> None:
    path = root / "reports/phase2/feature_dictionary.csv"
    _write_atomic_csv(path, FEATURE_DEFINITIONS)


def write_manual_guide(root: Path) -> None:
    report_dir = root / "reports/phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    guide = """# Phase 2 manual verification

## Outputs

- Canonical prepared 1-minute candles reuse the Phase 1 Parquet files at `data/raw/binance_usdm/parquet/klines_1m/`; they are referenced by manifests and are not copied or modified.
- 15-minute candidate candles: `data/processed/phase2/candles_15m/`.
- 1-minute features: `data/processed/phase2/features_1m/`.
- Complete 15-minute candle features: `data/processed/phase2/features_15m/`.
- Development manifest (June 1 inclusive to November 1 exclusive): `reports/phase2/development_manifest.csv`.
- Holdout manifest (November 1 inclusive to December 1 exclusive): `reports/phase2/holdout_manifest.csv`.
- Workbook: `reports/phase2/preparation_summary.xlsx`.
- Feature definitions: `reports/phase2/feature_dictionary.csv`.
- Quality details: `reports/phase2/quality_by_partition.csv`, `reports/phase2/missing_incomplete_candles.csv`, and `reports/phase2/symbol_statistics.csv`.
- Runtime metrics and log: `reports/phase2/resource_usage.json`, `reports/phase2/processing_metrics.csv`, and `reports/phase2/processing.log`.

## Inspect reports and a partition

Open `preparation_summary.xlsx` and review its Overall summary, Symbol coverage, Timeframe statistics, Feature descriptions, Missing incomplete data, Development vs holdout, and Representative samples sheets. Manifest rows are limited to the split dates recorded in their file; rows marked unavailable or failed have no data path.

From the project root, inspect one 15-minute partition:

```bash
.venv/bin/python - <<'PY'
import pandas as pd
path = 'data/processed/phase2/candles_15m/split=DEVELOPMENT/symbol=BTCUSDT/year=2026/month=06/BTCUSDT-15m-2026-06.parquet'
df = pd.read_parquet(path)
print(df.dtypes)
print(df[['open_time_utc', 'open', 'high', 'low', 'close', 'volume', 'observed_1m_candles', 'is_complete']].head(20).to_string(index=False))
PY
```

Use the split-specific, streaming loaders when reading prepared features; they yield one Parquet partition at a time and validate manifest date bounds:

```bash
.venv/bin/python - <<'PY'
from phase2_prepare import iter_development_partitions
for frame in iter_development_partitions('features_1m', symbols=['BTCUSDT']):
    print(frame[['feature_time_utc', 'close', 'return_1', 'rolling_volatility_20']].head())
    break
PY
```

The separate `iter_holdout_partitions` function is the only supplied holdout loader. Keep its outputs out of development feature fitting and candidate selection. No fitting or normalization is performed in Phase 2. If a future candidate fails an independent holdout test, retire that holdout for subsequent candidate selection and use a fresh unseen period for another independent acceptance attempt.

## Restart and status

Run ` .venv/bin/python phase2_prepare.py launch` to start or resume the detached job. Run `.venv/bin/python phase2_prepare.py status` for one concise progress snapshot. The process log is `reports/phase2/processing.log`; progress and restart checkpoints are in `reports/phase2/progress.sqlite`. A final summary and split manifests are written after all source partitions have been handled.
"""
    (report_dir / "manual_verification.md").write_text(guide, encoding="utf-8")
    _feature_dictionary_csv(root)


def smoke_test(root: Path) -> dict[str, Any]:
    root = root.resolve()
    report_dir = root / "reports/phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    source = source_path_for(root, "BTCUSDT", "2026-06")
    if not source.is_file():
        raise FileNotFoundError(f"Real-data smoke input not found: {source}")
    started = time.perf_counter()
    raw = pd.read_parquet(source, engine="pyarrow")
    standardized, quality = standardize_1m(raw, "BTCUSDT")
    assert len(standardized) == 43_200
    assert quality["invalid_timestamp_rows"] == 0
    assert quality["invalid_ohlc_rows"] == 0
    assert quality["duplicate_timestamp_rows"] == 0
    candles, issues = aggregate_15m(standardized, "BTCUSDT", "2026-06")
    assert len(candles) == 2_880 and candles["is_complete"].all()
    features_1m = build_features(standardized, "1m")
    features_15m = build_features(_feature_input_15m(candles), "15m")
    assert features_1m["return_1"].isna().iloc[0]
    assert features_1m["rolling_volatility_20"].notna().any()
    assert features_15m["rolling_volatility_20"].isna().iloc[:20].all()
    assert features_15m["rolling_volatility_20"].notna().any()
    output_bytes = 0
    # Exercise all output schemas and actual Parquet round-tripping in a temporary directory.
    with tempfile.TemporaryDirectory(prefix="phase2-smoke-", dir=report_dir) as temporary:
        temp_root = Path(temporary)
        outputs = {
            "candles_15m": candles,
            "features_1m": features_1m,
            "features_15m": features_15m,
        }
        for name, frame in outputs.items():
            path = temp_root / f"{name}.parquet"
            atomic_write_parquet(frame, path)
            restored = pd.read_parquet(path)
            assert len(restored) == len(frame)
            if name == "candles_15m":
                assert restored["is_complete"].all()
            output_bytes += path.stat().st_size
    result = {
        "status": "passed", "source_path": str(source), "sample_1m_rows": len(standardized),
        "sample_15m_rows": len(candles), "complete_15m_rows": int(candles["is_complete"].sum()),
        "incomplete_issues": len(issues), "feature_rows_1m": len(features_1m),
        "feature_rows_15m": len(features_15m), "sample_source_bytes": source.stat().st_size,
        "estimated_output_bytes": output_bytes,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    _write_atomic_json(report_dir / "smoke_test.json", result)
    print(json.dumps(result, indent=2))
    return result


def _read_manifest_for_loader(root: Path, split: str, dataset: str) -> pd.DataFrame:
    if dataset not in OUTPUT_DATASETS:
        raise ValueError(f"dataset must be one of {OUTPUT_DATASETS}")
    filename = "development_manifest.csv" if split == "DEVELOPMENT" else "holdout_manifest.csv"
    path = root / "reports/phase2" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    manifest = pd.read_csv(path, keep_default_na=False)
    expected_start, expected_end = expected_split_bounds(split)
    if not manifest.empty:
        if set(manifest["split"]) != {split}:
            raise ValueError(f"{filename} contains rows outside {split}")
        if not manifest["split_start_utc"].eq(expected_start).all() or not manifest["split_end_exclusive_utc"].eq(expected_end).all():
            raise ValueError(f"{filename} date boundaries do not match configured {split} boundaries")
    return manifest.loc[(manifest["dataset"] == dataset) & (manifest["status"] == "complete")].copy()


def _iter_manifest_partitions(root: Path, split: str, dataset: str, symbols: list[str] | None = None) -> Iterator[pd.DataFrame]:
    manifest = _read_manifest_for_loader(root.resolve(), split, dataset)
    if symbols:
        manifest = manifest.loc[manifest["symbol"].isin(symbols)]
    for row in manifest.sort_values(["symbol", "month"]).to_dict("records"):
        path = Path(row["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Manifest output is missing: {path}")
        # Read the single file directly. pandas.read_parquet(path) lets
        # PyArrow infer Hive partitions from parent directories such as
        # symbol=BTCUSDT; those inferred columns conflict with columns already
        # stored in the file (for example large_string vs dictionary symbol).
        frame = pq.ParquetFile(path).read().to_pandas()
        start = to_ms(row["split_start_utc"])
        end = to_ms(row["split_end_exclusive_utc"])
        time_column = "open_time_ms"
        if time_column in frame and len(frame):
            times = pd.to_numeric(frame[time_column], errors="coerce")
            valid_time = times.notna() & times.ge(0)
            if "is_valid_timestamp" in frame:
                valid_time &= frame["is_valid_timestamp"].fillna(False).astype(bool)
            if ((times[valid_time] < start) | (times[valid_time] >= end)).any():
                raise ValueError(f"{path} contains rows outside {split} split bounds")
        yield frame


def iter_development_partitions(dataset: str = "features_1m", root: Path | str = Path(__file__).resolve().parent, symbols: list[str] | None = None) -> Iterator[pd.DataFrame]:
    """Yield only development partitions; never includes a holdout manifest."""
    yield from _iter_manifest_partitions(Path(root), "DEVELOPMENT", dataset, symbols)


def iter_holdout_partitions(dataset: str = "features_1m", root: Path | str = Path(__file__).resolve().parent, symbols: list[str] | None = None) -> Iterator[pd.DataFrame]:
    """Yield holdout partitions only when explicitly requested by the caller."""
    yield from _iter_manifest_partitions(Path(root), "HOLDOUT", dataset, symbols)


def _preflight(root: Path) -> dict[str, Any]:
    manifest, _ = _read_phase1_inputs(root)
    total_input_bytes = 0
    available = 0
    for row in manifest.to_dict("records"):
        source = source_path_for(root, str(row["symbol"]), str(row["month"]))
        if source.is_file():
            total_input_bytes += source.stat().st_size
            available += 1
    smoke = json.loads((root / "reports/phase2/smoke_test.json").read_text(encoding="utf-8"))
    sample_input = max(int(smoke.get("sample_source_bytes", 1)), 1)
    sample_outputs = max(1, int(smoke.get("estimated_output_bytes", 0)))
    # Scale the measured smoke output ratio to the full input size and leave
    # headroom for symbol-to-symbol variation, temporary files, and reports.
    estimate = int(sample_outputs * (total_input_bytes / sample_input) * 1.35 + 1024**3)
    free = shutil.disk_usage(root).free
    return {
        "input_partitions_available": available,
        "input_parquet_bytes": total_input_bytes,
        "estimated_phase2_output_bytes_with_headroom": estimate,
        "free_disk_bytes": free,
        "sufficient_disk_space": free >= estimate,
    }


def launch(root: Path) -> dict[str, Any]:
    root = root.resolve()
    report_dir = root / "reports/phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    write_manual_guide(root)
    smoke_path = report_dir / "smoke_test.json"
    if not smoke_path.is_file():
        raise RuntimeError("Run `phase2_prepare.py smoke-test` before launch")
    plan = _preflight(root)
    _write_atomic_json(report_dir / "preflight.json", plan)
    if not plan["sufficient_disk_space"]:
        raise RuntimeError(f"Insufficient free disk space for conservative Phase 2 estimate: {plan}")
    job_path = report_dir / "job.json"
    if job_path.is_file():
        try:
            old = json.loads(job_path.read_text(encoding="utf-8"))
            pid = int(old.get("pid", 0))
            if pid > 0:
                os.kill(pid, 0)
                raise RuntimeError(f"Phase 2 process already appears active (PID {pid})")
        except ProcessLookupError:
            pass
        except (OSError, ValueError, TypeError):
            pass
    log_path = report_dir / "processing.log"
    with log_path.open("ab", buffering=0) as log_stream:
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "run", "--root", str(root)],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log_stream, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True,
        )
    job = {
        "pid": child.pid, "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "started", "log_path": str(log_path), "preflight": plan,
    }
    _write_atomic_json(job_path, job)
    return job


def status(root: Path) -> dict[str, Any]:
    root = root.resolve()
    report_dir = root / "reports/phase2"
    job_path = report_dir / "job.json"
    job: dict[str, Any] = {}
    if job_path.is_file():
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            job = {}
    pid = int(job.get("pid", 0) or 0)
    running = False
    if pid:
        try:
            os.kill(pid, 0)
            running = True
        except ProcessLookupError:
            running = False
        except PermissionError:
            running = True
    progress_path = report_dir / "progress.sqlite"
    counts: dict[str, int] = {}
    if progress_path.is_file():
        try:
            with sqlite3.connect(f"file:{progress_path}?mode=ro", uri=True, timeout=2) as conn:
                counts = dict(conn.execute("SELECT status,COUNT(*) FROM partition_progress GROUP BY status").fetchall())
        except sqlite3.Error:
            counts = {"progress_db_unavailable": 1}
    summary_path = report_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    result = {
        "status": "running" if running else summary.get("status", job.get("status", "not_started")),
        "pid": pid, "process_running": running, "progress_counts": counts,
        "log_path": job.get("log_path", str(report_dir / "processing.log")),
        "manifest_paths": [str(report_dir / "development_manifest.csv"), str(report_dir / "holdout_manifest.csv")],
        "summary": summary,
    }
    print(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Binance historical candle preparation")
    parser.add_argument("command", choices=("smoke-test", "launch", "run", "status"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workers", type=int, default=1, help="Parallel symbol workers for run (default: 1)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    root = args.root.resolve()
    if args.command == "smoke-test":
        smoke_test(root)
        return 0
    if args.command == "launch":
        job = launch(root)
        print(json.dumps(job, indent=2))
        return 0
    if args.command == "status":
        status(root)
        return 0
    try:
        summary = run_pipeline(root, workers=args.workers)
        print(json.dumps(summary, indent=2))
        return 1 if summary.get("status") == "completed_with_failures" else 0
    except Exception as exc:
        print(f"Phase 2 run could not start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
