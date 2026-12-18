from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    index: int
    validation_month: str
    train_start_utc: str
    train_end_exclusive_utc: str
    validation_start_utc: str
    validation_end_exclusive_utc: str
    purge_horizon_ms: int


def generate_expanding_folds(
    validation_months: Iterable[str],
    *,
    horizon_bars: int,
    interval_ms: int,
    development_start_utc: str,
    development_end_utc: str,
) -> list[WalkForwardFold]:
    """Create ordered monthly validation windows with an expanding train span."""
    months = list(validation_months)
    if not months or months != sorted(set(months)):
        raise ValueError("validation_months must be non-empty, unique, and chronological")
    if horizon_bars < 1 or interval_ms < 1:
        raise ValueError("horizon_bars and interval_ms must be positive")
    dev_start = pd.Timestamp(development_start_utc)
    dev_end = pd.Timestamp(development_end_utc)
    dev_start = dev_start.tz_localize("UTC") if dev_start.tzinfo is None else dev_start.tz_convert("UTC")
    dev_end = dev_end.tz_localize("UTC") if dev_end.tzinfo is None else dev_end.tz_convert("UTC")
    if dev_start >= dev_end:
        raise ValueError("development period must be non-empty")
    folds: list[WalkForwardFold] = []
    for index, month in enumerate(months, start=1):
        try:
            start = pd.Timestamp(f"{month}-01T00:00:00Z")
            if start.strftime("%Y-%m") != month:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid validation month {month!r}; expected YYYY-MM") from exc
        end = start + pd.offsets.MonthBegin(1)
        if start < dev_start or end > dev_end:
            raise ValueError(f"Validation month {month} is outside the development period")
        folds.append(WalkForwardFold(
            index=index,
            validation_month=month,
            train_start_utc=dev_start.isoformat(),
            train_end_exclusive_utc=start.isoformat(),
            validation_start_utc=start.isoformat(),
            validation_end_exclusive_utc=end.isoformat(),
            purge_horizon_ms=int(horizon_bars) * int(interval_ms),
        ))
    return folds


def chronological_training_mask(open_times_ms: pd.Series, label_end_times_ms: pd.Series, validation_start_ms: int) -> np.ndarray:
    """Keep only training samples whose forward labels end before validation."""
    times = pd.to_numeric(open_times_ms, errors="coerce").to_numpy(dtype="float64")
    label_ends = pd.to_numeric(label_end_times_ms, errors="coerce").to_numpy(dtype="float64")
    return np.isfinite(times) & np.isfinite(label_ends) & (times < validation_start_ms) & (label_ends < validation_start_ms)


def chronological_validation_mask(
    open_times_ms: pd.Series,
    label_end_times_ms: pd.Series,
    *,
    validation_start_ms: int,
    validation_end_ms: int,
) -> np.ndarray:
    times = pd.to_numeric(open_times_ms, errors="coerce").to_numpy(dtype="float64")
    label_ends = pd.to_numeric(label_end_times_ms, errors="coerce").to_numpy(dtype="float64")
    return np.isfinite(times) & np.isfinite(label_ends) & (times >= validation_start_ms) & (times < validation_end_ms) & (label_ends < validation_end_ms)
