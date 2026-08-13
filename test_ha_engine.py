"""
Unit tests for Module 2: Heikin-Ashi Engine & MultiSymbolHAEngine (ha_engine.py)
"""

import pytest
from models import StandardCandle, HACandle
from ha_engine import HACalculator, MultiSymbolHAEngine


def test_first_candle_seeding():
    """Verify that the very first HA candle seeds HA_Open = (Standard_Open + Standard_Close) / 2."""
    calc = HACalculator()
    std1 = StandardCandle(
        symbol="BTCUSDT", timestamp=1000, open=100.0, high=110.0, low=90.0, close=105.0, volume=10.0
    )
    ha1 = calc.process_candle(std1)

    expected_ha_open = (100.0 + 105.0) / 2.0  # 102.5
    expected_ha_close = (100.0 + 110.0 + 90.0 + 105.0) / 4.0  # 101.25
    expected_ha_high = max(110.0, expected_ha_open, expected_ha_close)  # 110.0
    expected_ha_low = min(90.0, expected_ha_open, expected_ha_close)  # 90.0

    assert ha1.open == pytest.approx(expected_ha_open)
    assert ha1.close == pytest.approx(expected_ha_close)
    assert ha1.high == pytest.approx(expected_ha_high)
    assert ha1.low == pytest.approx(expected_ha_low)
    assert ha1.symbol == "BTCUSDT"
    assert ha1.timestamp == 1000


def test_subsequent_ha_calculation():
    """Verify subsequent HA candles calculate HA_Open from previous HA_Open and HA_Close."""
    calc = HACalculator()

    std1 = StandardCandle("BTCUSDT", 1000, 100.0, 110.0, 95.0, 105.0, 10.0)
    ha1 = calc.process_candle(std1)

    std2 = StandardCandle("BTCUSDT", 2000, 106.0, 120.0, 104.0, 118.0, 15.0)
    ha2 = calc.process_candle(std2)

    expected_ha2_open = (ha1.open + ha1.close) / 2.0
    expected_ha2_close = (106.0 + 120.0 + 104.0 + 118.0) / 4.0
    expected_ha2_high = max(120.0, expected_ha2_open, expected_ha2_close)
    expected_ha2_low = min(104.0, expected_ha2_open, expected_ha2_close)

    assert ha2.open == pytest.approx(expected_ha2_open)
    assert ha2.close == pytest.approx(expected_ha2_close)
    assert ha2.high == pytest.approx(expected_ha2_high)
    assert ha2.low == pytest.approx(expected_ha2_low)
    assert len(calc.ha_buffer) == 2


def test_multi_symbol_ha_engine_routing():
    """Verify MultiSymbolHAEngine routes standard candles to isolated per-symbol calculators."""
    engine = MultiSymbolHAEngine()

    btc_c1 = StandardCandle("BTCUSDT", 1000, 100.0, 105.0, 95.0, 102.0, 10.0)
    eth_c1 = StandardCandle("ETHUSDT", 1000, 3000.0, 3100.0, 2950.0, 3050.0, 50.0)

    # First candle processing returns None (need at least 2 for pair)
    res_btc1 = engine.process_closed_candle(btc_c1)
    res_eth1 = engine.process_closed_candle(eth_c1)
    assert res_btc1 is None
    assert res_eth1 is None

    btc_c2 = StandardCandle("BTCUSDT", 2000, 102.0, 110.0, 101.0, 108.0, 12.0)
    res_btc2 = engine.process_closed_candle(btc_c2)

    assert res_btc2 is not None
    ha1, ha2 = res_btc2
    assert ha1.symbol == "BTCUSDT"
    assert ha2.symbol == "BTCUSDT"
    assert "BTCUSDT" in engine.calculators
    assert "ETHUSDT" in engine.calculators
    assert len(engine.calculators["BTCUSDT"].ha_buffer) == 2
    assert len(engine.calculators["ETHUSDT"].ha_buffer) == 1
