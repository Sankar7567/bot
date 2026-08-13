"""
Unit tests for Persistent Trade Logger (trade_logger.py)
"""

import os
import csv
import tempfile
import pytest
from trade_logger import TradeLogger, log_trade, CSV_HEADERS


def test_trade_logger_creates_csv_and_appends_row():
    """Test that TradeLogger creates CSV with headers and appends trade rows."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test_trades.csv")
        logger = TradeLogger(log_filepath=log_file)

        params = {
            "symbol": "DRIFTUSDT",
            "side": "SELL",
            "entry_price": 0.01124,
            "sl_price": 0.01126,
            "tp_price": 0.01116,
            "quantity": 3114500,
            "risk_usd": 62.29,
            "max_leverage": 50,
        }

        # Log a DEMO trade
        logger.log_trade(params, mode="DEMO", status="Executed Successfully (DRY-RUN - No Real Money Used).")

        # Log a REAL trade
        logger.log_trade(params, mode="REAL", status="🚀 LIVE ORDER PLACED ON BINANCE FUTURES (SL & TP Attached).")

        assert os.path.exists(log_file)

        with open(log_file, mode="r", encoding="utf-8") as f:
            reader = list(csv.reader(f))

        assert len(reader) == 3  # Header + 2 rows
        assert reader[0] == CSV_HEADERS

        # Check DEMO row
        assert reader[1][1] == "DEMO"
        assert reader[1][2] == "DRIFTUSDT"
        assert reader[1][3] == "SELL"
        assert float(reader[1][4]) == 0.01124
        assert float(reader[1][7]) == 3114500

        # Check REAL row
        assert reader[2][1] == "REAL"
        assert "LIVE ORDER PLACED" in reader[2][10]


def test_log_trade_convenience_function():
    """Test log_trade convenience function."""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "helper_trades.csv")
        params = {
            "symbol": "BTCUSDT",
            "side": "BUY",
            "entry_price": 100000.0,
            "sl_price": 99500.0,
            "tp_price": 102500.0,
            "quantity": 0.1,
            "risk_usd": 50.0,
            "max_leverage": 50,
        }

        res_path = log_trade(params, mode="DEMO", status="OK", log_filepath=log_file)
        assert res_path == log_file
        assert os.path.exists(log_file)
