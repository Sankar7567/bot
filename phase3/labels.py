from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def build_excursion_labels(
    candles: pd.DataFrame,
    *,
    horizon_bars: int,
    interval_ms: int,
    minimum_directional_return: float,
    round_trip_cost_fraction: float,
) -> pd.DataFrame:
    """Attach forward-only targets; model inputs remain the Phase 2 feature columns.

    A signal is observed at candle close and enters at the next candle open. The
    label horizon includes that next candle and ends after ``horizon_bars``.
    Any sample whose entry-to-exit path has a timestamp gap is omitted.
    """
    if horizon_bars < 1 or interval_ms < 1:
        raise ValueError("horizon_bars and interval_ms must be positive")
    if minimum_directional_return < 0 or round_trip_cost_fraction < 0:
        raise ValueError("label thresholds and execution costs cannot be negative")
    if candles.empty:
        return _empty_labels(candles)
    required = {"open_time_ms", "close_time_ms", "open", "high", "low", "close", "symbol"}
    missing = sorted(required - set(candles.columns))
    if missing:
        raise ValueError(f"Candle frame missing label inputs: {missing}")
    if candles["symbol"].nunique(dropna=False) > 1:
        raise ValueError("Build labels one symbol at a time to prevent cross-symbol paths")

    frame = candles.sort_values("open_time_ms", kind="stable").reset_index(drop=True).copy()
    n = len(frame)
    output = frame.iloc[: max(0, n - horizon_bars)].copy()
    output["target_direction"] = 0
    output["target_adverse_excursion"] = np.nan
    output["target_favorable_excursion"] = np.nan
    output["label_end_time_ms"] = np.nan
    if n <= horizon_bars:
        return output.iloc[0:0].copy()

    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype="float64")
    times = pd.to_numeric(frame["open_time_ms"], errors="coerce").to_numpy(dtype="float64")
    close_times = pd.to_numeric(frame["close_time_ms"], errors="coerce").to_numpy(dtype="float64")
    signal_count = n - horizon_bars
    window_high = sliding_window_view(highs[1:], horizon_bars)[:signal_count].max(axis=1)
    window_low = sliding_window_view(lows[1:], horizon_bars)[:signal_count].min(axis=1)
    entry = opens[1 : signal_count + 1]
    horizon_close = closes[horizon_bars : horizon_bars + signal_count]
    # Every interval from the signal close through the final outcome candle must
    # be contiguous. Prefix sums make the check linear rather than per-sample.
    diffs = np.diff(times[: signal_count + horizon_bars])
    bad = (~np.isfinite(diffs)) | (diffs != interval_ms)
    bad_prefix = np.r_[0, np.cumsum(bad.astype(np.int64))]
    valid_path = (bad_prefix[horizon_bars:] - bad_prefix[:signal_count]) == 0
    valid_prices = (
        np.isfinite(entry) & np.isfinite(window_high) & np.isfinite(window_low)
        & np.isfinite(horizon_close) & (entry > 0) & (window_high >= window_low)
    )
    valid = valid_path & valid_prices
    net_long = (horizon_close - entry) / entry - round_trip_cost_fraction
    net_short = (entry - horizon_close) / entry - round_trip_cost_fraction
    long_wins = valid & (net_long >= minimum_directional_return) & (net_long >= net_short)
    short_wins = valid & (net_short >= minimum_directional_return) & (net_short > net_long)
    directions = np.zeros(signal_count, dtype="int8")
    directions[long_wins] = 1
    directions[short_wins] = -1

    adverse = np.full(signal_count, np.nan, dtype="float64")
    favorable = np.full(signal_count, np.nan, dtype="float64")
    long_indices = np.flatnonzero(long_wins)
    short_indices = np.flatnonzero(short_wins)
    adverse[long_indices] = np.maximum(0.0, (entry[long_indices] - window_low[long_indices]) / entry[long_indices])
    favorable[long_indices] = np.maximum(0.0, (window_high[long_indices] - entry[long_indices]) / entry[long_indices])
    adverse[short_indices] = np.maximum(0.0, (window_high[short_indices] - entry[short_indices]) / entry[short_indices])
    favorable[short_indices] = np.maximum(0.0, (entry[short_indices] - window_low[short_indices]) / entry[short_indices])

    output["target_direction"] = directions
    output["target_adverse_excursion"] = adverse
    output["target_favorable_excursion"] = favorable
    output["label_end_time_ms"] = close_times[horizon_bars : horizon_bars + signal_count]
    return output.loc[valid].reset_index(drop=True)


def _empty_labels(frame: pd.DataFrame) -> pd.DataFrame:
    empty = frame.copy()
    empty["target_direction"] = pd.Series(dtype="int8")
    empty["target_adverse_excursion"] = pd.Series(dtype="float64")
    empty["target_favorable_excursion"] = pd.Series(dtype="float64")
    empty["label_end_time_ms"] = pd.Series(dtype="float64")
    return empty
