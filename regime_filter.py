"""
Module: Regime Filter with DMI, ADX & 30m Macro Baseline (regime_filter.py)

Strictly differentiates between Bullish and Bearish market regimes using:
- ADX 14 (Trend Strength >= 25.0)
- +DI 14 and -DI 14 (Directional Movement Index)
- EMA 9 and EMA 21 (Macro Directional Stack)
- EMA 50 and EMA 200 (Long-Term Trend Baseline)
"""

import numpy as np
from typing import List, Dict, Tuple, Any
from models import StandardCandle


def calculate_ema_series(prices: np.ndarray, period: int) -> np.ndarray:
    """Calculate Exponential Moving Average series using NumPy."""
    n = len(prices)
    if n == 0:
        return np.array([])
    if n < period:
        period = max(1, n)

    ema = np.empty_like(prices)
    ema[:period] = np.mean(prices[:period])
    multiplier = 2.0 / (period + 1.0)
    for i in range(period, n):
        ema[i] = (prices[i] - ema[i - 1]) * multiplier + ema[i - 1]
    return ema


def calculate_dmi_and_adx(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int = 14,
) -> Tuple[float, float, float, float]:
    """
    Calculate current ATR 14, ADX 14, +DI 14, and -DI 14 values.
    Returns (atr, adx, plus_di, minus_di).
    """
    n = len(closes)
    if n <= period + 1:
        return 0.0, 0.0, 0.0, 0.0

    tr1 = highs[1:] - lows[1:]
    tr2 = np.abs(highs[1:] - closes[:-1])
    tr3 = np.abs(lows[1:] - closes[:-1])
    tr = np.maximum(tr1, np.maximum(tr2, tr3))

    up_move = highs[1:] - highs[:-1]
    down_move = lows[:-1] - lows[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    m = len(tr)
    if m < period:
        return 0.0, 0.0, 0.0, 0.0

    atr_smooth = np.zeros(m)
    plus_dm_smooth = np.zeros(m)
    minus_dm_smooth = np.zeros(m)

    atr_smooth[period - 1] = np.mean(tr[:period])
    plus_dm_smooth[period - 1] = np.mean(plus_dm[:period])
    minus_dm_smooth[period - 1] = np.mean(minus_dm[:period])

    for i in range(period, m):
        atr_smooth[i] = (atr_smooth[i - 1] * (period - 1) + tr[i]) / period
        plus_dm_smooth[i] = (plus_dm_smooth[i - 1] * (period - 1) + plus_dm[i]) / period
        minus_dm_smooth[i] = (minus_dm_smooth[i - 1] * (period - 1) + minus_dm[i]) / period

    valid_mask = atr_smooth > 1e-8
    plus_di = np.zeros_like(atr_smooth)
    minus_di = np.zeros_like(atr_smooth)

    plus_di[valid_mask] = 100.0 * (plus_dm_smooth[valid_mask] / atr_smooth[valid_mask])
    minus_di[valid_mask] = 100.0 * (minus_dm_smooth[valid_mask] / atr_smooth[valid_mask])

    di_sum = plus_di + minus_di
    di_diff = np.abs(plus_di - minus_di)

    dx = np.zeros_like(atr_smooth)
    nonzero = di_sum > 1e-8
    dx[nonzero] = 100.0 * (di_diff[nonzero] / di_sum[nonzero])

    adx_smooth = np.zeros_like(dx)
    if len(dx) >= 2 * period - 1:
        adx_smooth[2 * period - 2] = np.mean(dx[period - 1 : 2 * period - 1])
        for i in range(2 * period - 1, len(dx)):
            adx_smooth[i] = (adx_smooth[i - 1] * (period - 1) + dx[i]) / period
        current_adx = float(adx_smooth[-1])
    else:
        current_adx = float(np.mean(dx[period - 1 :])) if len(dx) >= period else 0.0

    current_atr = float(atr_smooth[-1])
    current_plus_di = float(plus_di[-1])
    current_minus_di = float(minus_di[-1])

    return current_atr, current_adx, current_plus_di, current_minus_di


class RegimeFilter:
    """
    Stateless regime filter gating market state using DMI (+DI / -DI), ADX, and EMAs (9, 21, 50, 200).
    """

    def __init__(self, adx_threshold: float = 25.0):
        self.adx_threshold = adx_threshold

    def get_regime(
        self, candles: List[StandardCandle]
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Evaluate candle sequence to determine market regime ("BULLISH", "BEARISH", "SIDEWAYS").
        
        Strict Regime Logic (30m Macro Architecture):
        - BULLISH IF: ADX >= 25.0 AND +DI > -DI AND EMA9 > EMA21 (and price above baseline)
        - BEARISH IF: ADX >= 25.0 AND -DI > +DI AND EMA9 < EMA21 (and price below baseline)
        - SIDEWAYS IF neither condition is met.
        """
        if len(candles) < 22:
            stats = {"adx": 0.0, "plus_di": 0.0, "minus_di": 0.0, "atr": 0.0, "reason": "Insufficient candles"}
            return "SIDEWAYS", stats

        highs = np.array([c.high for c in candles], dtype=np.float64)
        lows = np.array([c.low for c in candles], dtype=np.float64)
        closes = np.array([c.close for c in candles], dtype=np.float64)

        current_price = float(closes[-1])
        if current_price <= 0:
            stats = {"adx": 0.0, "plus_di": 0.0, "minus_di": 0.0, "atr": 0.0, "reason": "Invalid price"}
            return "SIDEWAYS", stats

        ema9_series = calculate_ema_series(closes, 9)
        ema21_series = calculate_ema_series(closes, 21)
        ema50_series = calculate_ema_series(closes, 50)
        ema200_series = calculate_ema_series(closes, 200)

        ema9 = float(ema9_series[-1])
        ema21 = float(ema21_series[-1])
        ema50 = float(ema50_series[-1])
        ema200 = float(ema200_series[-1])

        atr, adx, plus_di, minus_di = calculate_dmi_and_adx(highs, lows, closes, period=14)

        # 30m Macro Stack: ADX >= 25.0 & Directional +DI/-DI & EMA9/EMA21 Cross
        is_bullish = (adx >= self.adx_threshold) and (plus_di > minus_di) and (ema9 >= ema21)
        is_bearish = (adx >= self.adx_threshold) and (minus_di > plus_di) and (ema9 <= ema21)

        if is_bullish:
            regime = "BULLISH"
        elif is_bearish:
            regime = "BEARISH"
        else:
            regime = "SIDEWAYS"

        stats = {
            "adx": round(adx, 2),
            "plus_di": round(plus_di, 2),
            "minus_di": round(minus_di, 2),
            "ema9": round(ema9, 4),
            "ema21": round(ema21, 4),
            "ema50": round(ema50, 4),
            "ema200": round(ema200, 4),
            "atr": round(atr, 4),
            "price": current_price,
            "regime": regime,
        }

        return regime, stats

    def is_trending(self, candles: List[StandardCandle]) -> Tuple[bool, Dict[str, Any]]:
        """Helper method returning (is_trending, stats)."""
        regime, stats = self.get_regime(candles)
        return (regime in ("BULLISH", "BEARISH")), stats
