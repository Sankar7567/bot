"""
Unit tests for Module: regime_filter.py (DMI & Macro Baseline Edition)
"""

import pytest
from models import StandardCandle
from regime_filter import RegimeFilter


def generate_trending_candles(symbol: str = "BTCUSDT", trend: str = "up", count: int = 50) -> list[StandardCandle]:
    candles = []
    base_price = 100.0
    for i in range(count):
        if trend == "up":
            price = base_price + (i * 2.0)
        elif trend == "down":
            price = base_price - (i * 2.0)
        else:
            price = base_price + (i % 2) * 0.5

        open_p = price
        close_p = price + (1.0 if trend == "up" else (-1.0 if trend == "down" else 0.1))
        high_p = max(open_p, close_p) + 1.0
        low_p = min(open_p, close_p) - 1.0

        c = StandardCandle(
            symbol=symbol,
            timestamp=1000 + i * 900000,
            open=open_p,
            high=high_p,
            low=low_p,
            close=close_p,
            volume=100.0 + i,
        )
        candles.append(c)
    return candles


def test_regime_filter_strong_uptrend():
    rf = RegimeFilter(adx_threshold=20.0)
    candles = generate_trending_candles("BTCUSDT", trend="up", count=50)

    regime, stats = rf.get_regime(candles)

    assert regime == "BULLISH"
    assert stats["plus_di"] > stats["minus_di"]
    assert stats["adx"] >= 20.0


def test_regime_filter_strong_downtrend():
    rf = RegimeFilter(adx_threshold=20.0)
    candles = generate_trending_candles("BTCUSDT", trend="down", count=50)

    regime, stats = rf.get_regime(candles)

    assert regime == "BEARISH"
    assert stats["minus_di"] > stats["plus_di"]
    assert stats["adx"] >= 20.0


def test_regime_filter_sideways_market():
    rf = RegimeFilter(adx_threshold=25.0)
    candles = generate_trending_candles("BTCUSDT", trend="flat", count=50)

    regime, stats = rf.get_regime(candles)

    assert regime == "SIDEWAYS"
