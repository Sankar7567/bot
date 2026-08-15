"""
Unit tests for Persistent State & History Manager (state_manager.py)
"""

import os
import json
import sqlite3
import tempfile
import pytest
from state_manager import StateManager
from paper_engine import LocalPaperEngine


def test_state_manager_save_and_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = os.path.join(tmpdir, "state.json")
        db_file = os.path.join(tmpdir, "history.db")
        sm = StateManager(state_filepath=state_file, db_filepath=db_file)

        assert not sm.exists()
        assert sm.load_state() is None

        dummy_state = {
            "initial_balance": 10.0,
            "virtual_balance": 15.5,
            "virtual_equity": 15.5,
            "cumulative_realized_pnl": 5.5,
            "total_fees_paid": 0.05,
            "total_trades": 3,
            "wins": 2,
            "losses": 1,
            "win_rate": 66.67,
            "roi_pct": 55.0,
            "active_position": {
                "symbol": "BTCUSDT",
                "side": "BUY",
                "qty": 0.01,
                "entry_price": 50000.0,
                "sl_price": 49000.0,
                "tp_price": 53000.0,
            },
            "trade_history": [
                {
                    "symbol": "ETHUSDT",
                    "side": "BUY",
                    "qty": 0.1,
                    "entry_price": 3000.0,
                    "exit_price": 3100.0,
                    "net_pnl": 9.9,
                    "outcome": "TP_HIT",
                }
            ],
        }

        success = sm.save_state(dummy_state)
        assert success is True
        assert sm.exists()

        loaded = sm.load_state()
        assert loaded is not None
        assert loaded["virtual_balance"] == 15.5
        assert loaded["active_position"]["symbol"] == "BTCUSDT"
        assert len(loaded["trade_history"]) == 1
        assert loaded["trade_history"][0]["symbol"] == "ETHUSDT"


def test_paper_engine_persistence_across_restarts():
    """Verify that a second LocalPaperEngine instance restores balance and positions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = os.path.join(tmpdir, "state.json")
        db_file = os.path.join(tmpdir, "history.db")
        csv_file = os.path.join(tmpdir, "trades.csv")

        # Instance 1: Open trade and take profit
        engine1 = LocalPaperEngine(
            initial_balance_usdt=10.0,
            log_filepath=csv_file,
            state_filepath=state_file,
            db_filepath=db_file,
            enable_persistence=True,
        )
        assert engine1.virtual_balance == 10.0

        engine1.open_position(
            symbol="SOLUSDT",
            side="BUY",
            qty=2.0,
            entry_price=100.0,
            sl_price=95.0,
            tp_price=115.0,
            applied_leverage=20,
        )

        # Trigger Take Profit
        closed = engine1.check_active_position(current_high=120.0, current_low=99.0, current_close=116.0)
        assert closed is not None
        assert engine1.virtual_balance > 10.0
        final_bal1 = engine1.virtual_balance

        # Instance 2: Simulates bot restart
        engine2 = LocalPaperEngine(
            initial_balance_usdt=10.0,  # default is 10, but should restore final_bal1
            log_filepath=csv_file,
            state_filepath=state_file,
            db_filepath=db_file,
            enable_persistence=True,
        )

        assert engine2.virtual_balance == pytest.approx(final_bal1, rel=1e-3)
        assert len(engine2.trade_history) == 1
        assert engine2.trade_history[0]["symbol"] == "SOLUSDT"
        assert engine2.trade_history[0]["outcome"] == "TP_HIT"
        assert engine2.active_position is None


def test_paper_engine_open_position_survives_restart():
    """Verify that an active open position survives bot restart."""
    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = os.path.join(tmpdir, "state.json")
        db_file = os.path.join(tmpdir, "history.db")
        csv_file = os.path.join(tmpdir, "trades.csv")

        engine1 = LocalPaperEngine(
            initial_balance_usdt=10.0,
            log_filepath=csv_file,
            state_filepath=state_file,
            db_filepath=db_file,
            enable_persistence=True,
        )

        engine1.open_position(
            symbol="AVAXUSDT",
            side="BUY",
            qty=5.0,
            entry_price=20.0,
            sl_price=19.0,
            tp_price=23.0,
            applied_leverage=10,
        )

        # Restart bot
        engine2 = LocalPaperEngine(
            initial_balance_usdt=10.0,
            log_filepath=csv_file,
            state_filepath=state_file,
            db_filepath=db_file,
            enable_persistence=True,
        )

        has_pos, pos = engine2.has_active_position()
        assert has_pos is True
        assert pos is not None
        assert pos["symbol"] == "AVAXUSDT"
        assert pos["side"] == "BUY"
        assert pos["qty"] == 5.0
        assert pos["entry_price"] == 20.0

        # Close position in restarted engine
        closed = engine2.check_active_position(current_high=24.0, current_low=19.5, current_close=23.5)
        assert closed is not None
        assert closed["outcome"] == "TP_HIT"
        assert engine2.active_position is None
        assert engine2.virtual_balance > 10.0


def test_reset_state():
    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = os.path.join(tmpdir, "state.json")
        db_file = os.path.join(tmpdir, "history.db")

        engine = LocalPaperEngine(
            initial_balance_usdt=10.0,
            state_filepath=state_file,
            db_filepath=db_file,
            enable_persistence=True,
        )
        engine.open_position("BTCUSDT", "BUY", 1.0, 50000.0, 49000.0, 53000.0)
        assert engine.active_position is not None

        engine.reset_state(initial_balance=10.0)
        assert engine.virtual_balance == 10.0
        assert engine.active_position is None
        assert len(engine.trade_history) == 0
