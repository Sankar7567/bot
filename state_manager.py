"""
Module: Persistent State & History Manager (state_manager.py)

Provides robust JSON and SQLite persistence across bot restarts:
1. Virtual wallet balance and equity tracking.
2. Cumulative realized PnL, win/loss statistics, and total fees paid.
3. Active open position tracking (symbol, side, entry, SL, TP, size, leverage, timestamps).
4. Full historical trade logs.
5. Atomic disk writes to prevent data corruption during unexpected restarts.
"""

import os
import json
import sqlite3
import time
import datetime
import logging
from typing import Dict, Any, Optional, List, Tuple

import config

logger = logging.getLogger(__name__)


class StateManager:
    """
    Manages persistent state for trading bots using atomic JSON writes
    and optional SQLite trade history logging.
    """

    def __init__(
        self,
        state_filepath: Optional[str] = None,
        db_filepath: Optional[str] = None,
    ):
        self.state_filepath = state_filepath or getattr(config, "STATE_FILE", "state.json")
        self.db_filepath = db_filepath or getattr(config, "DB_FILE", "trading_history.db")
        self._init_sqlite_db()

    def _init_sqlite_db(self) -> None:
        """Initializes SQLite database tables for long-term relational querying."""
        if not self.db_filepath:
            return
        try:
            with sqlite3.connect(self.db_filepath) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        qty REAL NOT NULL,
                        entry_price REAL NOT NULL,
                        exit_price REAL NOT NULL,
                        sl_price REAL NOT NULL,
                        tp_price REAL NOT NULL,
                        applied_leverage INTEGER,
                        gross_pnl REAL,
                        total_fees REAL,
                        net_pnl REAL,
                        outcome TEXT,
                        duration_sec REAL,
                        opened_at REAL,
                        opened_at_str TEXT,
                        closed_at REAL,
                        closed_at_str TEXT,
                        final_balance REAL
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS state_snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL,
                        timestamp_str TEXT,
                        virtual_balance REAL,
                        virtual_equity REAL,
                        cumulative_pnl REAL,
                        total_trades INTEGER,
                        win_rate REAL,
                        has_active_position INTEGER,
                        active_symbol TEXT
                    )
                    """
                )
                conn.commit()
        except Exception as e:
            logger.warning(f"Failed to initialize SQLite database ({self.db_filepath}): {e}")

    def exists(self) -> bool:
        """Checks if a state file already exists on disk."""
        return os.path.exists(self.state_filepath) and os.path.getsize(self.state_filepath) > 0

    def load_state(self) -> Optional[Dict[str, Any]]:
        """
        Loads the persistent state from state.json.
        Returns None if file does not exist or cannot be parsed.
        """
        if not self.exists():
            return None

        try:
            with open(self.state_filepath, "r", encoding="utf-8") as f:
                state_data = json.load(f)
            if isinstance(state_data, dict):
                return state_data
            return None
        except Exception as e:
            logger.error(f"Error loading persistent state from {self.state_filepath}: {e}")
            return None

    def save_state(self, state_data: Dict[str, Any]) -> bool:
        """
        Atomically saves state to state.json to avoid partial/corrupt writes.
        Also syncs trade history and state snapshots to SQLite.
        """
        try:
            now_ts = time.time()
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            state_data["last_updated_ts"] = now_ts
            state_data["last_updated"] = now_str

            # Atomic file write: write to temp file, then atomically rename
            temp_filepath = f"{self.state_filepath}.tmp"
            with open(temp_filepath, "w", encoding="utf-8") as f:
                json.dump(state_data, f, indent=2)

            os.replace(temp_filepath, self.state_filepath)

            # Sync to SQLite best-effort
            self._sync_sqlite_snapshot(state_data)
            return True
        except Exception as e:
            logger.error(f"Failed to save state to {self.state_filepath}: {e}")
            return False

    def _sync_sqlite_snapshot(self, state_data: Dict[str, Any]) -> None:
        """Appends snapshot to SQLite for performance auditing."""
        if not self.db_filepath:
            return
        try:
            with sqlite3.connect(self.db_filepath) as conn:
                cursor = conn.cursor()
                act_pos = state_data.get("active_position")
                has_pos = 1 if act_pos else 0
                act_sym = act_pos.get("symbol", "") if act_pos else ""

                cursor.execute(
                    """
                    INSERT INTO state_snapshots (
                        timestamp, timestamp_str, virtual_balance, virtual_equity,
                        cumulative_pnl, total_trades, win_rate, has_active_position, active_symbol
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        state_data.get("last_updated_ts", time.time()),
                        state_data.get("last_updated", ""),
                        state_data.get("virtual_balance", 0.0),
                        state_data.get("virtual_equity", 0.0),
                        state_data.get("cumulative_realized_pnl", 0.0),
                        state_data.get("total_trades", 0),
                        state_data.get("win_rate", 0.0),
                        has_pos,
                        act_sym,
                    ),
                )
                conn.commit()
        except Exception as e:
            logger.debug(f"SQLite snapshot sync skipped: {e}")

    def record_closed_trade_db(self, trade: Dict[str, Any]) -> None:
        """Inserts a closed trade into the SQLite trades table."""
        if not self.db_filepath:
            return
        try:
            with sqlite3.connect(self.db_filepath) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO trades (
                        symbol, side, qty, entry_price, exit_price, sl_price, tp_price,
                        applied_leverage, gross_pnl, total_fees, net_pnl, outcome,
                        duration_sec, opened_at, opened_at_str, closed_at, closed_at_str, final_balance
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trade.get("symbol", ""),
                        trade.get("side", ""),
                        float(trade.get("qty", 0.0)),
                        float(trade.get("entry_price", 0.0)),
                        float(trade.get("exit_price", 0.0)),
                        float(trade.get("sl_price", 0.0)),
                        float(trade.get("tp_price", 0.0)),
                        int(trade.get("applied_leverage", 20)),
                        float(trade.get("gross_pnl", 0.0)),
                        float(trade.get("total_fees", 0.0)),
                        float(trade.get("net_pnl", 0.0)),
                        trade.get("outcome", ""),
                        float(trade.get("duration_sec", 0.0)),
                        float(trade.get("opened_at", 0.0)),
                        trade.get("opened_at_str", ""),
                        float(trade.get("closed_at", 0.0)),
                        trade.get("closed_at_str", ""),
                        float(trade.get("final_balance", 0.0)),
                    ),
                )
                conn.commit()
        except Exception as e:
            logger.warning(f"Failed to record trade in SQLite database: {e}")

    def reset_state(self, initial_balance: float = config.VIRTUAL_INITIAL_BALANCE) -> Dict[str, Any]:
        """Resets the state file to clean initial state."""
        fresh_state = {
            "initial_balance": float(initial_balance),
            "virtual_balance": float(initial_balance),
            "virtual_equity": float(initial_balance),
            "cumulative_realized_pnl": 0.0,
            "total_fees_paid": 0.0,
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "roi_pct": 0.0,
            "active_position": None,
            "trade_history": [],
            "last_updated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_updated_ts": time.time(),
        }
        self.save_state(fresh_state)
        return fresh_state
