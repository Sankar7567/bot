"""
Unit tests for Module: Risk Management Engine & Pre-Trade Safety Checks (risk_manager.py)
"""

import pytest
import math
from models import HACandle, StandardCandle
from risk_manager import (
    RiskManager,
    RiskValidationResult,
    validate_trade_risk,
    calculate_trade_parameters,
    _is_candle,
    _get_candle_hlc,
)


@pytest.fixture
def risk_mgr():
    return RiskManager(
        risk_pct=0.05,
        default_account_balance=1000.0,
        max_leverage=50,
        rr_ratio=5.0,
        min_sl_buffer_pct=0.0015,
        min_notional_usd=5.0,
    )


def test_candle_helpers():
    """Test _is_candle and _get_candle_hlc helper functions on various types."""
    ha = HACandle("BTCUSDT", 1000, 100.0, 110.0, 90.0, 105.0, 10.0)
    std = StandardCandle("BTCUSDT", 1000, 100.0, 110.0, 90.0, 105.0, 10.0)
    d = {"low": 90.0, "high": 110.0, "close": 105.0}
    raw_list = [1000, 100.0, 110.0, 90.0, 105.0, 10.0]

    assert _is_candle(ha) is True
    assert _is_candle(std) is True
    assert _is_candle(d) is True
    assert _is_candle(raw_list) is True
    assert _is_candle(None) is False
    assert _is_candle("invalid") is False

    assert _get_candle_hlc(ha) == (90.0, 110.0, 105.0)
    assert _get_candle_hlc(std) == (90.0, 110.0, 105.0)
    assert _get_candle_hlc(d) == (90.0, 110.0, 105.0)
    assert _get_candle_hlc(raw_list) == (90.0, 110.0, 105.0)


def test_micro_swing_sl_buy_calculation(risk_mgr):
    """Test 3-Candle Micro Swing Low SL for BUY setups."""
    c1 = HACandle("BTCUSDT", 1000, 100.0, 105.0, 95.0, 102.0, 10.0)
    c2 = HACandle("BTCUSDT", 2000, 102.0, 106.0, 93.0, 104.0, 10.0)
    c3 = HACandle("BTCUSDT", 3000, 104.0, 110.0, 98.0, 108.0, 10.0)

    sl, raw_dist, min_dist, eff_dist = risk_mgr.calculate_3candle_micro_swing_sl(
        side="BUY",
        entry_price=108.0,
        candle_1=c1,
        candle_2=c2,
        candle_3=c3,
    )

    assert sl == 93.0  # min(95.0, 93.0, 98.0)
    assert raw_dist == 15.0  # 108.0 - 93.0
    assert min_dist == 108.0 * 0.0015
    assert eff_dist == 15.0


def test_micro_swing_sl_sell_calculation(risk_mgr):
    """Test 3-Candle Micro Swing High SL for SELL setups."""
    c1 = HACandle("ETHUSDT", 1000, 2000.0, 2010.0, 1990.0, 2005.0, 10.0)
    c2 = HACandle("ETHUSDT", 2000, 2005.0, 2025.0, 1995.0, 2000.0, 10.0)
    c3 = HACandle("ETHUSDT", 3000, 2000.0, 2008.0, 1980.0, 1995.0, 10.0)

    sl, raw_dist, min_dist, eff_dist = risk_mgr.calculate_3candle_micro_swing_sl(
        side="SELL",
        entry_price=1995.0,
        candle_1=c1,
        candle_2=c2,
        candle_3=c3,
    )

    assert sl == 2025.0  # max(2010.0, 2025.0, 2008.0)
    assert raw_dist == 30.0  # 2025.0 - 1995.0
    assert eff_dist == 30.0


def test_minimum_distance_buffer_volatility_compression(risk_mgr):
    """Test 0.15% minimum distance buffer guard when candles are compressed."""
    c1 = HACandle("ETHUSDT", 1000, 2000.0, 2000.01, 1999.99, 2000.0, 10.0)
    c2 = HACandle("ETHUSDT", 2000, 2000.0, 2000.01, 2000.00, 2000.0, 10.0)
    c3 = HACandle("ETHUSDT", 3000, 2000.0, 2000.00, 2000.00, 2000.0, 10.0)

    sl, raw_dist, min_dist, eff_dist = risk_mgr.calculate_3candle_micro_swing_sl(
        side="BUY",
        entry_price=2000.0,
        candle_1=c1,
        candle_2=c2,
        candle_3=c3,
    )

    assert min_dist == 3.0  # 2000 * 0.0015
    assert eff_dist == 3.0  # Raw distance was 0.01, clamped to min_dist
    assert sl == 1997.0    # 2000 - 3.0


def test_tp_calculation(risk_mgr):
    """Test 1:5 RR Take Profit Calculation."""
    tp_buy = risk_mgr.calculate_tp_price(entry_price=100.0, effective_sl_distance=2.0, side="BUY", rr_ratio=5.0)
    assert tp_buy == 110.0  # 100 + 5 * 2

    tp_sell = risk_mgr.calculate_tp_price(entry_price=100.0, effective_sl_distance=2.0, side="SELL", rr_ratio=5.0)
    assert tp_sell == 90.0   # 100 - 5 * 2


def test_position_sizing_and_notional_cap(risk_mgr):
    """Test 5% equity risk position sizing and 50x leverage notional ceiling."""
    qty, risk_usd, max_notional, applied_lev = risk_mgr.calculate_position_size(
        account_balance=1000.0,
        entry_price=100.0,
        effective_sl_distance=2.0,
        risk_pct=0.05,
        max_leverage=50,
    )

    assert risk_usd == 50.0
    assert max_notional == 1000.0 * 50 * 0.95  # 47,500
    assert qty == 25.0  # 50 / 2 = 25 units -> Notional = 2,500 < 47,500
    assert applied_lev == 3  # ceil(2500 / 1000) = 3x


def test_validate_trade_risk_valid_trade(risk_mgr):
    """Test pre-trade risk validation for valid setups."""
    params = {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "account_balance": 1000.0,
        "risk_usd": 50.0,
        "max_leverage": 50,
        "entry_price": 50000.0,
        "sl_price": 49500.0,
        "tp_price": 52500.0,
        "effective_sl_distance": 500.0,
        "min_sl_distance": 75.0,
        "quantity": 0.1,
    }

    res = risk_mgr.validate_trade_risk(params, current_account_balance=1000.0)
    assert res.is_valid is True
    assert "passed" in res.reason.lower()


def test_validate_trade_risk_balance_violations(risk_mgr):
    """Test rejection on zero or negative balance."""
    params = {"symbol": "BTCUSDT", "side": "BUY", "account_balance": 0.0, "entry_price": 100.0, "sl_price": 98.0, "tp_price": 110.0, "quantity": 1.0}
    res = risk_mgr.validate_trade_risk(params, current_account_balance=0.0)
    assert res.is_valid is False
    assert "positive" in res.reason.lower()


def test_validate_trade_risk_directional_hierarchy_violations(risk_mgr):
    """Test rejection when SL/TP hierarchy is inverted."""
    # BUY setup where SL > Entry
    params_buy_bad = {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "account_balance": 1000.0,
        "risk_usd": 50.0,
        "entry_price": 100.0,
        "sl_price": 105.0,  # Invalid! SL > Entry for BUY
        "tp_price": 120.0,
        "quantity": 10.0,
    }
    res1 = risk_mgr.validate_trade_risk(params_buy_bad)
    assert res1.is_valid is False
    assert "hierarchy" in res1.reason.lower()

    # SELL setup where TP > Entry
    params_sell_bad = {
        "symbol": "BTCUSDT",
        "side": "SELL",
        "account_balance": 1000.0,
        "risk_usd": 50.0,
        "entry_price": 100.0,
        "sl_price": 105.0,
        "tp_price": 110.0,  # Invalid! TP > Entry for SELL
        "quantity": 10.0,
    }
    res2 = risk_mgr.validate_trade_risk(params_sell_bad)
    assert res2.is_valid is False
    assert "hierarchy" in res2.reason.lower()


def test_validate_trade_risk_minimum_notional_violation(risk_mgr):
    """Test rejection when order notional is below Binance 5 USDT minimum."""
    params = {
        "symbol": "DOGEUSDT",
        "side": "BUY",
        "account_balance": 1000.0,
        "risk_usd": 50.0,
        "entry_price": 0.10,
        "sl_price": 0.09,
        "tp_price": 0.15,
        "effective_sl_distance": 0.01,
        "min_sl_distance": 0.00015,
        "quantity": 10.0,  # Notional = 10 * 0.10 = $1.00 < $5.00
    }
    res = risk_mgr.validate_trade_risk(params)
    assert res.is_valid is False
    assert "minimum notional" in res.reason.lower()


def test_validate_trade_risk_invalid_prices(risk_mgr):
    """Test rejection on NaN, Inf, or negative price values."""
    params_nan = {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "account_balance": 1000.0,
        "risk_usd": 50.0,
        "entry_price": float("nan"),
        "sl_price": 95.0,
        "tp_price": 120.0,
        "quantity": 1.0,
    }
    res = risk_mgr.validate_trade_risk(params_nan)
    assert res.is_valid is False
    assert "invalid price" in res.reason.lower()


def test_small_balance_eth_trade_account_scale_math(risk_mgr, capsys):
    """
    Test Account-Scale Risk & Reward Math matching Master Prompt ETHUSDT example:
    Account Equity: $1.68 USDT
    Target Risk (5%): $0.084 USDT
    Target Reward (25% / 1:5 RR): $0.420 USDT
    Entry: $1,800.00
    SL: $1,794.60 (Distance $5.40 / 0.30%)
    TP: $1,827.00 (Distance $27.00 / 1.50%)
    Quantity: 0.0156 ETH
    Notional: $28.00 USDT (Leverage: 17x)
    """
    from risk_manager import print_risk_reward_verification

    params = risk_mgr.calculate_trade_parameters(
        symbol="ETHUSDT",
        side="BUY",
        entry_price=1800.00,
        prev_candle_low=1794.60,
        prev_candle_high=1805.00,
        account_balance=1.68,
    )

    assert params["symbol"] == "ETHUSDT"
    assert params["side"] == "BUY"
    assert params["account_balance"] == 1.68
    assert params["account_equity"] == 1.68
    assert params["target_risk_usd"] == 0.084  # 1.68 * 0.05
    assert params["target_reward_usd"] == 0.420  # 1.68 * 0.25
    assert params["entry_price"] == 1800.00
    assert params["sl_price"] == 1794.60
    assert params["effective_sl_distance"] == 5.40
    assert params["tp_price"] == 1827.00
    assert params["tp_distance"] == 27.00
    assert params["quantity"] == 0.0156  # 0.084 / 5.40 = 0.015555... rounded to 0.0156
    assert params["notional_value"] == 28.00  # 0.015555... * 1800
    assert params["applied_leverage"] == 17  # ceil(28.00 / 1.68) = 17x <= 50x

    # Test verification log output
    print_risk_reward_verification(params)
    captured = capsys.readouterr().out
    assert "📊 [RISK & REWARD VERIFICATION] ETHUSDT" in captured
    assert "Account Equity: $1.68 USDT" in captured
    assert "Target Reward (25% / 1:5.0 RR): $0.420 USDT" in captured or "Target Reward (25% / 1:5 RR): $0.420 USDT" in captured
    assert "Entry Price: $1,800.00" in captured
    assert "Stop Loss Price: $1,794.60 (Distance: $5.40 / 0.30%)" in captured
    assert "Take Profit Price: $1,827.00 (Distance: $27.00 / 1.50%)" in captured
    assert "Calculated Position Quantity: 0.016 ETH" in captured or "0.0156 ETH" in captured or "0.015 ETH" in captured
    assert "Notional Position Value: $28.00 USDT (Leverage: 17x)" in captured


def test_validate_sl_tp_hierarchy():
    """Test validate_sl_tp_hierarchy price direction validation."""
    from risk_manager import validate_sl_tp_hierarchy

    # BUY Valid: SL < Entry < TP
    assert validate_sl_tp_hierarchy("BUY", entry_price=100.0, sl_price=98.0, tp_price=110.0) is True

    # BUY Invalid: SL >= Entry
    assert validate_sl_tp_hierarchy("BUY", entry_price=100.0, sl_price=101.0, tp_price=110.0) is False

    # BUY Invalid: Entry >= TP
    assert validate_sl_tp_hierarchy("BUY", entry_price=100.0, sl_price=98.0, tp_price=99.0) is False

    # SELL Valid: SL > Entry > TP
    assert validate_sl_tp_hierarchy("SELL", entry_price=100.0, sl_price=102.0, tp_price=90.0) is True

    # SELL Invalid: SL <= Entry
    assert validate_sl_tp_hierarchy("SELL", entry_price=100.0, sl_price=99.0, tp_price=90.0) is False

    # SELL Invalid: Entry <= TP
    assert validate_sl_tp_hierarchy("SELL", entry_price=100.0, sl_price=102.0, tp_price=105.0) is False


def test_calculate_bulletproof_position_size_margin_cap():
    """
    Test calculate_bulletproof_position_size caps margin to 80% of free balance:
    If account balance is $1.00 USDT, 80% free margin = $0.80 USDT.
    At 20x leverage, max allowable notional = $16.00 USDT.
    """
    from risk_manager import calculate_bulletproof_position_size

    # Trade where unconstrained quantity would require $5.00 margin on a $1.00 account
    qty, notional = calculate_bulletproof_position_size(
        exchange=None,
        symbol="ETHUSDT",
        free_balance=1.00,
        total_equity=1.00,
        entry_price=100.0,
        sl_price=99.9,  # Very tight SL -> raw_qty = 0.05 / 0.1 = 0.5 -> notional = $50 -> margin at 20x = $2.50 > $0.80
        max_leverage=20,
    )

    # Required margin should be capped to 80% ($0.80) -> notional = $0.80 * 20 = $16.00 -> qty = 0.16
    assert notional <= (1.00 * 0.80 * 20) + 1e-4
    assert qty == 0.16


