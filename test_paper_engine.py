"""
Unit tests for Local Paper Trading Engine (paper_engine.py)
"""

import pytest
from paper_engine import LocalPaperEngine


def test_paper_engine_initial_state():
    engine = LocalPaperEngine(initial_balance_usdt=10.0, enable_persistence=False)
    assert engine.virtual_balance == 10.0
    assert engine.virtual_equity == 10.0
    has_pos, pos = engine.has_active_position()
    assert has_pos is False
    assert pos is None


def test_paper_engine_open_position():
    engine = LocalPaperEngine(initial_balance_usdt=10.0, enable_persistence=False)
    success = engine.open_position(
        symbol="DOGEUSDT",
        side="BUY",
        qty=50.0,
        entry_price=0.10,
        sl_price=0.095,
        tp_price=0.115,
        applied_leverage=20,
        atr=0.003,
    )
    assert success is True
    has_pos, pos = engine.has_active_position()
    assert has_pos is True
    assert pos["symbol"] == "DOGEUSDT"
    assert pos["side"] == "BUY"
    assert pos["qty"] == 50.0
    assert pos["notional_value"] == 5.0
    assert pos["entry_fee"] == 5.0 * 0.0005  # $0.0025


def test_paper_engine_take_profit_hit():
    engine = LocalPaperEngine(initial_balance_usdt=10.0, enable_persistence=False)
    engine.open_position(
        symbol="DOGEUSDT",
        side="BUY",
        qty=50.0,
        entry_price=0.10,
        sl_price=0.095,
        tp_price=0.115,
        applied_leverage=20,
    )

    # Bar does not reach TP or SL
    res_none = engine.check_active_position(current_high=0.105, current_low=0.098, current_close=0.102)
    assert res_none is None
    assert engine.active_position is not None

    # Bar reaches Take Profit (0.115)
    closed = engine.check_active_position(current_high=0.118, current_low=0.100, current_close=0.116)
    assert closed is not None
    assert closed["outcome"] == "TP_HIT"
    assert closed["exit_price"] == 0.115
    assert closed["gross_pnl"] == (0.115 - 0.10) * 50.0  # +$0.75 gross
    assert closed["net_pnl"] > 0.70  # After taker fees
    assert engine.virtual_balance > 10.70
    assert engine.active_position is None

    # Performance summary check
    summary = engine.get_performance_summary()
    assert summary["total_trades"] == 1
    assert summary["wins"] == 1
    assert summary["win_rate"] == 100.0


def test_paper_engine_stop_loss_hit():
    engine = LocalPaperEngine(initial_balance_usdt=10.0, enable_persistence=False)
    engine.open_position(
        symbol="XRPUSDT",
        side="SELL",
        qty=10.0,
        entry_price=0.50,
        sl_price=0.52,
        tp_price=0.44,
        applied_leverage=20,
    )

    # Bar triggers Stop Loss (0.52) for short position
    closed = engine.check_active_position(current_high=0.53, current_low=0.49, current_close=0.51)
    assert closed is not None
    assert closed["outcome"] == "SL_HIT"
    assert closed["exit_price"] == 0.52
    assert closed["gross_pnl"] == (0.50 - 0.52) * 10.0  # -$0.20 gross
    assert closed["net_pnl"] < -0.20  # After fees
    assert engine.virtual_balance < 10.0
    assert engine.active_position is None

    summary = engine.get_performance_summary()
    assert summary["total_trades"] == 1
    assert summary["losses"] == 1
    assert summary["win_rate"] == 0.0
