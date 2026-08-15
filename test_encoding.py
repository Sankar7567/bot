"""
Unit tests for UTF-8 encoding safeguards, emoji logging, and file persistence (test_encoding.py)
Verifies that Windows 'charmap' / cp1252 encoding constraints do not crash stdout, logging, or state files.
"""

import io
import json
import logging
import os
import sys
import tempfile
import pytest
from state_manager import StateManager
from paper_engine import LocalPaperEngine
from trade_logger import TradeLogger


def test_emoji_stream_encoding_with_replace():
    """Verify that a stream configured with errors='replace' does not raise UnicodeEncodeError."""
    buffer = io.BytesIO()
    # Simulate a stream wrapped in utf-8 with error replacement
    text_stream = io.TextIOWrapper(buffer, encoding="utf-8", errors="replace")

    sample_emojis = "📄 💾 💰 🔥 🎯 ❌ 🌐 🔍 🔴 🛑 🚀 ⚡"
    text_stream.write(f"[WALLET UPDATE] {sample_emojis}\n")
    text_stream.flush()

    raw_output = buffer.getvalue().decode("utf-8")
    assert "[WALLET UPDATE]" in raw_output
    assert "💰" in raw_output
    assert "📄" in raw_output


def test_emoji_logging_handler_utf8():
    """Verify that logging messages containing emojis execute without raising UnicodeEncodeError."""
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    test_logger = logging.getLogger("test_utf8_logger")
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(handler)

    test_logger.info("📄 [PAPER TRADE OPENED] BTCUSDT BUY @ $50000.00")
    test_logger.info("💾 [STATE RESTORED] Restored $10.00 USDT")
    test_logger.info("💰 [WALLET UPDATE] Current Balance: $10.00 USDT | Realized PnL: $0.00")
    test_logger.info("🎯 [TAKE PROFIT HIT] SOLUSDT | ❌ [STOP LOSS HIT] DOGEUSDT")

    output = log_capture.getvalue()
    assert "📄 [PAPER TRADE OPENED]" in output
    assert "💾 [STATE RESTORED]" in output
    assert "💰 [WALLET UPDATE]" in output
    assert "🎯 [TAKE PROFIT HIT]" in output


def test_state_manager_persists_unicode_and_emojis():
    """Verify that state_manager saves and loads state dictionaries containing Unicode and emojis without corruption."""
    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = os.path.join(tmpdir, "state.json")
        db_file = os.path.join(tmpdir, "history.db")
        sm = StateManager(state_filepath=state_file, db_filepath=db_file)

        state_data = {
            "virtual_balance": 12.50,
            "virtual_equity": 12.50,
            "initial_balance": 10.00,
            "cumulative_realized_pnl": 2.50,
            "total_fees_paid": 0.01,
            "total_trades": 1,
            "wins": 1,
            "losses": 0,
            "win_rate": 100.0,
            "roi_pct": 25.0,
            "active_position": {
                "symbol": "ETHUSDT",
                "side": "BUY",
                "notes": "🎯 Target reached with 🔥 strong momentum",
            },
            "trade_history": [
                {
                    "symbol": "BTCUSDT",
                    "side": "BUY",
                    "outcome": "🎯 [TAKE PROFIT HIT]",
                    "status_note": "Closed with profit 💰",
                }
            ],
        }

        assert sm.save_state(state_data) is True
        loaded = sm.load_state()
        assert loaded is not None
        assert loaded["active_position"]["notes"] == "🎯 Target reached with 🔥 strong momentum"
        assert loaded["trade_history"][0]["outcome"] == "🎯 [TAKE PROFIT HIT]"


def test_trade_logger_writes_utf8_emojis():
    """Verify that TradeLogger writes and reads CSV rows with emojis without encoding issues."""
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_file = os.path.join(tmpdir, "trades.csv")
        tl = TradeLogger(log_filepath=csv_file)

        params = {
            "symbol": "BTCUSDT",
            "side": "BUY",
            "entry_price": 50000.0,
            "sl_price": 49000.0,
            "tp_price": 53000.0,
            "quantity": 0.01,
            "risk_usd": 10.0,
            "max_leverage": 20,
        }

        tl.log_trade(params, mode="PAPER", status="🎯 TP_HIT (Net PnL: +$30.00 💰)")

        with open(csv_file, "r", encoding="utf-8") as f:
            content = f.read()

        assert "BTCUSDT" in content
        assert "🎯 TP_HIT" in content
        assert "💰" in content
