"""
Module: Persistent Trade Logger (trade_logger.py)
Appends executed trades to trades_log.csv in both DEMO and REAL modes.

CSV Schema:
timestamp, mode, symbol, side, entry_price, sl_price, tp_price, position_size, risk_usd, leverage, status
"""

import csv
import datetime
import os
from typing import Dict, Any, Optional

import config

CSV_HEADERS = [
    "timestamp",
    "mode",
    "symbol",
    "side",
    "entry_price",
    "sl_price",
    "tp_price",
    "position_size",
    "risk_usd",
    "leverage",
    "status",
]


class TradeLogger:
    """Persistent CSV Trade Logger for recording executed trades."""

    def __init__(self, log_filepath: Optional[str] = None):
        self.log_filepath = log_filepath or getattr(config, "TRADES_LOG_FILE", "trades_log.csv")
        self._ensure_header()

    def _ensure_header(self) -> None:
        """Create CSV file with header if it does not already exist."""
        if not os.path.exists(self.log_filepath):
            try:
                with open(self.log_filepath, mode="w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(CSV_HEADERS)
            except Exception as e:
                print(f"Error initializing trade log CSV ({self.log_filepath}): {e}")

    def log_trade(
        self,
        params: Dict[str, Any],
        mode: str,
        status: str,
    ) -> str:
        """
        Appends an executed trade entry to the CSV log.
        Returns the log filepath on success.
        """
        now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        symbol = params.get("symbol", "")
        side = params.get("side", "")
        entry_price = params.get("entry_price", 0.0)
        sl_price = params.get("sl_price", 0.0)
        tp_price = params.get("tp_price", 0.0)
        position_size = params.get("quantity", 0.0)
        risk_usd = params.get("risk_usd", 0.0)
        leverage = params.get("max_leverage", getattr(config, "MAX_LEVERAGE", 50))

        row = [
            now_str,
            mode.upper(),
            symbol,
            side.upper(),
            entry_price,
            sl_price,
            tp_price,
            position_size,
            risk_usd,
            leverage,
            status,
        ]

        self._ensure_header()
        try:
            with open(self.log_filepath, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(row)
        except Exception as e:
            print(f"Error logging trade to CSV ({self.log_filepath}): {e}")

        return self.log_filepath


# Module-level default instance and helper
default_logger = TradeLogger()


def log_trade(params: Dict[str, Any], mode: str, status: str, log_filepath: Optional[str] = None) -> str:
    """Convenience helper function to log a trade."""
    logger_inst = TradeLogger(log_filepath) if log_filepath else default_logger
    return logger_inst.log_trade(params, mode, status)
