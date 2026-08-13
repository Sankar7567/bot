"""
Unit tests for Module 3: 3-Candle Pattern Transition Detector (strategy_signal.py)
"""

import pytest
from models import HACandle
from strategy_signal import StrategySignalDetector


@pytest.fixture
def detector():
    return StrategySignalDetector(wick_tolerance=0.01)


def test_evaluate_3candle_buy_signal_sequence(detector):
    """
    BUY Sequence (ALL MUST BE TRUE):
    1. Regime == "BULLISH"
    2. Candle 1 MUST be RED (ha_close < ha_open)
    3. Candle 2 MUST be GREEN (ha_close > ha_open) AND NOT Strong Green (has lower wick or doji)
    4. Candle 3 MUST be STRONG GREEN (ha_close > ha_open & zero lower wick)
    """
    c1_red = HACandle("BTCUSDT", 1000, 100.0, 101.0, 90.0, 92.0, 10.0)      # Red
    c2_weak_green = HACandle("BTCUSDT", 2000, 92.0, 100.0, 88.0, 98.0, 15.0)  # Green with lower wick (88.0 < 92.0)
    c3_strong_green = HACandle("BTCUSDT", 3000, 98.0, 115.0, 98.0, 112.0, 20.0) # Strong Green (Low == Open)

    # Valid 3-candle BUY sequence in BULLISH regime -> BUY
    sig_buy = detector.evaluate_3candle_signal(c1_red, c2_weak_green, c3_strong_green, regime="BULLISH")
    assert sig_buy == "BUY"

    # In BEARISH regime -> NONE
    assert detector.evaluate_3candle_signal(c1_red, c2_weak_green, c3_strong_green, regime="BEARISH") == "NONE"

    # If Candle 1 was Green -> NONE
    c1_green = HACandle("BTCUSDT", 1000, 100.0, 108.0, 99.0, 105.0, 10.0)
    assert detector.evaluate_3candle_signal(c1_green, c2_weak_green, c3_strong_green, regime="BULLISH") == "NONE"

    # If Candle 2 was Strong Green -> NONE
    c2_strong_green = HACandle("BTCUSDT", 2000, 92.0, 100.0, 92.0, 99.0, 15.0)
    assert detector.evaluate_3candle_signal(c1_red, c2_strong_green, c3_strong_green, regime="BULLISH") == "NONE"


def test_evaluate_3candle_sell_signal_sequence(detector):
    """
    SELL Sequence (ALL MUST BE TRUE):
    1. Regime == "BEARISH"
    2. Candle 1 MUST be GREEN (ha_close > ha_open)
    3. Candle 2 MUST be RED (ha_close < ha_open) AND NOT Strong Red (has upper wick or doji)
    4. Candle 3 MUST be STRONG RED (ha_close < ha_open & zero upper wick)
    """
    c1_green = HACandle("BTCUSDT", 1000, 100.0, 110.0, 99.0, 108.0, 10.0)    # Green
    c2_weak_red = HACandle("BTCUSDT", 2000, 108.0, 112.0, 98.0, 100.0, 15.0)   # Red with upper wick (112.0 > 108.0)
    c3_strong_red = HACandle("BTCUSDT", 3000, 100.0, 100.0, 85.0, 88.0, 20.0)  # Strong Red (High == Open)

    # Valid 3-candle SELL sequence in BEARISH regime -> SELL
    sig_sell = detector.evaluate_3candle_signal(c1_green, c2_weak_red, c3_strong_red, regime="BEARISH")
    assert sig_sell == "SELL"

    # In BULLISH regime -> NONE
    assert detector.evaluate_3candle_signal(c1_green, c2_weak_red, c3_strong_red, regime="BULLISH") == "NONE"

    # If Candle 1 was Red -> NONE
    c1_red = HACandle("BTCUSDT", 1000, 100.0, 101.0, 90.0, 92.0, 10.0)
    assert detector.evaluate_3candle_signal(c1_red, c2_weak_red, c3_strong_red, regime="BEARISH") == "NONE"

    # If Candle 2 was Strong Red -> NONE
    c2_strong_red = HACandle("BTCUSDT", 2000, 108.0, 108.0, 95.0, 96.0, 15.0)
    assert detector.evaluate_3candle_signal(c1_green, c2_strong_red, c3_strong_red, regime="BEARISH") == "NONE"
