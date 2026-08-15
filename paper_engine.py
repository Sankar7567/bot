"""
Module: Zero-Risk Real-Data Local Paper Trading Engine (paper_engine.py)

Simulates live Binance USD-M Futures order execution against real market data:
1. Virtual wallet balance & equity management (e.g. $10.00 USDT starting capital)
2. Realistic taker fee simulation (0.05% entry + 0.05% exit = 0.10% round-trip)
3. Dynamic 1.5x ATR Stop Loss & 1:3 Risk-to-Reward Take Profit evaluation
4. Real-time intrabar High/Low/Close price monitoring
5. Persistent CSV trade journaling and performance statistics
"""

import time
import datetime
import logging
from typing import Dict, Any, Optional, List, Tuple

import config
import trade_logger
from state_manager import StateManager

logger = logging.getLogger(__name__)


class LocalPaperEngine:
    """
    High-Fidelity In-Memory & Persistent Paper Trading Engine.
    Executes zero-risk trades locally against live Binance exchange data.
    Maintains persistent wallet balance, cumulative PnL, active positions, and trade history across restarts.
    """

    def __init__(
        self,
        initial_balance_usdt: float = config.VIRTUAL_INITIAL_BALANCE,
        taker_fee_rate: float = 0.0005,  # 0.05% taker fee per side
        log_filepath: Optional[str] = None,
        state_filepath: Optional[str] = None,
        db_filepath: Optional[str] = None,
        enable_persistence: bool = True,
    ):
        self.initial_balance = float(initial_balance_usdt)
        self.virtual_balance = float(initial_balance_usdt)
        self.virtual_equity = float(initial_balance_usdt)
        self.taker_fee_rate = taker_fee_rate
        self.log_filepath = log_filepath or getattr(config, "TRADES_LOG_FILE", "trades_log.csv")
        self.enable_persistence = enable_persistence

        self.state_manager: Optional[StateManager] = (
            StateManager(state_filepath=state_filepath, db_filepath=db_filepath)
            if enable_persistence
            else None
        )

        self.active_position: Optional[Dict[str, Any]] = None
        self.trade_history: List[Dict[str, Any]] = []

        if self.enable_persistence and self.state_manager:
            loaded_state = self.state_manager.load_state()
            if loaded_state:
                self.initial_balance = float(loaded_state.get("initial_balance", self.initial_balance))
                self.virtual_balance = float(loaded_state.get("virtual_balance", self.virtual_balance))
                self.virtual_equity = float(loaded_state.get("virtual_equity", self.virtual_balance))
                self.active_position = loaded_state.get("active_position", None)
                self.trade_history = loaded_state.get("trade_history", [])

                summary = self.get_performance_summary()
                pos_str = f"{self.active_position['symbol']} ({self.active_position.get('side', 'BUY')})" if self.active_position else "None"
                print(
                    f"💾 [STATE RESTORED] Loaded persistent state from {self.state_manager.state_filepath} | "
                    f"Wallet: ${self.virtual_balance:.2f} USDT | Realized PnL: ${summary['total_net_pnl']:+.2f} | "
                    f"Closed Trades: {summary['total_trades']} | Open Position: {pos_str}"
                )
            else:
                self._save_state()

    def _save_state(self) -> None:
        """Saves current state to persistent storage if persistence is enabled."""
        if not self.enable_persistence or not self.state_manager:
            return

        summary = self.get_performance_summary()
        state_data = {
            "initial_balance": float(self.initial_balance),
            "virtual_balance": round(float(self.virtual_balance), 4),
            "virtual_equity": round(float(self.virtual_equity), 4),
            "cumulative_realized_pnl": summary["total_net_pnl"],
            "total_fees_paid": round(sum(t.get("total_fees", 0.0) for t in self.trade_history), 4),
            "total_trades": summary["total_trades"],
            "wins": summary["wins"],
            "losses": summary["losses"],
            "win_rate": summary["win_rate"],
            "roi_pct": summary["roi_pct"],
            "active_position": self.active_position,
            "trade_history": self.trade_history,
        }
        self.state_manager.save_state(state_data)

    def reset_state(self, initial_balance: Optional[float] = None) -> Dict[str, Any]:
        """Resets paper trading state to clean initial balance and empty history."""
        target_bal = float(initial_balance) if initial_balance is not None else float(config.VIRTUAL_INITIAL_BALANCE)
        self.initial_balance = target_bal
        self.virtual_balance = target_bal
        self.virtual_equity = target_bal
        self.active_position = None
        self.trade_history = []
        if self.enable_persistence and self.state_manager:
            return self.state_manager.reset_state(initial_balance=target_bal)
        return self.get_performance_summary()

    def has_active_position(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Returns whether a paper position is currently active."""
        if self.active_position is not None:
            return True, self.active_position
        return False, None

    def open_position(
        self,
        symbol: str,
        side: str,
        qty: float,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        applied_leverage: int = 20,
        atr: Optional[float] = None,
    ) -> bool:
        """
        Simulate opening a paper trading position at real market price.
        """
        if self.active_position is not None:
            print(f"⚠️ [PAPER ENGINE] Position already active for {self.active_position['symbol']}. Ignoring new entry.")
            return False

        side_upper = side.upper()
        notional_value = qty * entry_price
        entry_fee = notional_value * self.taker_fee_rate
        self.virtual_equity = self.virtual_balance - entry_fee

        sl_dist = abs(entry_price - sl_price)
        tp_dist = abs(tp_price - entry_price)
        rr_ratio = tp_dist / max(sl_dist, 1e-8)

        now_ts = time.time()
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.active_position = {
            "symbol": symbol,
            "side": side_upper,
            "qty": float(qty),
            "quantity": float(qty),
            "entry_price": float(entry_price),
            "sl_price": float(sl_price),
            "tp_price": float(tp_price),
            "sl_distance": float(sl_dist),
            "tp_distance": float(tp_dist),
            "rr_ratio": float(rr_ratio),
            "applied_leverage": int(applied_leverage),
            "notional_value": float(notional_value),
            "entry_fee": float(entry_fee),
            "atr": float(atr) if atr is not None else 0.0,
            "opened_at": now_ts,
            "opened_at_str": now_str,
        }

        self._save_state()

        base_asset = symbol.replace("/", "").split(":")[0].replace("USDT", "")
        print(f"\n==================================================")
        print(f"📄 [PAPER TRADE OPENED] {symbol} {side_upper}")
        print(f"--------------------------------------------------")
        print(f"Virtual Wallet Balance: ${self.virtual_balance:.2f} USDT")
        print(f"Entry Price: ${entry_price:,.5f}")
        print(f"Stop Loss:   ${sl_price:,.5f} (Distance: ${sl_dist:,.5f})")
        print(f"Take Profit: ${tp_price:,.5f} (Reward:   ${tp_dist:,.5f} | 1:{rr_ratio:.1f} RR)")
        print(f"Order Size:  {qty:,.4f} {base_asset} (Notional: ${notional_value:,.2f} USDT @ {applied_leverage}x)")
        print(f"Entry Fee:   ${entry_fee:.4f} USDT (0.05% Taker)")
        print(f"==================================================\n")

        return True

    def check_active_position(
        self,
        current_high: float,
        current_low: float,
        current_close: float,
        symbol: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluates active paper position against latest candle or live tick data.
        Trigger priority:
        - If both SL and TP price levels are within the bar range, SL triggers first (conservative risk safety).
        - Returns closed trade dict if an exit occurred, else None.
        """
        if not self.active_position:
            return None

        pos = self.active_position
        if symbol and pos["symbol"] != symbol:
            return None

        side = pos["side"]
        entry = pos["entry_price"]
        sl = pos["sl_price"]
        tp = pos["tp_price"]
        qty = pos["qty"]

        hit_sl = False
        hit_tp = False
        exit_price = 0.0

        if side == "BUY":
            if current_low <= sl:
                hit_sl = True
                exit_price = sl
            elif current_high >= tp:
                hit_tp = True
                exit_price = tp
        elif side == "SELL":
            if current_high >= sl:
                hit_sl = True
                exit_price = sl
            elif current_low <= tp:
                hit_tp = True
                exit_price = tp

        if hit_sl or hit_tp:
            return self._close_position(exit_price=exit_price, is_sl=hit_sl, is_tp=hit_tp)

        # Calculate live floating unrealized PnL for logging
        if side == "BUY":
            unrealized_pnl = (current_close - entry) * qty
        else:
            unrealized_pnl = (entry - current_close) * qty

        self.virtual_equity = self.virtual_balance + unrealized_pnl - pos["entry_fee"]
        self._save_state()
        return None

    def _close_position(self, exit_price: float, is_sl: bool, is_tp: bool) -> Dict[str, Any]:
        """Internal helper to settle paper trade PnL, fees, and journal."""
        pos = self.active_position
        side = pos["side"]
        entry = pos["entry_price"]
        qty = pos["qty"]
        symbol = pos["symbol"]

        if side == "BUY":
            gross_pnl = (exit_price - entry) * qty
        else:
            gross_pnl = (entry - exit_price) * qty

        exit_fee = (exit_price * qty) * self.taker_fee_rate
        total_fees = pos["entry_fee"] + exit_fee
        net_pnl = gross_pnl - total_fees

        self.virtual_balance += net_pnl
        self.virtual_equity = self.virtual_balance

        now_ts = time.time()
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        duration_sec = now_ts - pos["opened_at"]

        status_badge = "❌ [STOP LOSS HIT]" if is_sl else "🎯 [TAKE PROFIT HIT]"
        status_label = "SL_HIT" if is_sl else "TP_HIT"

        trade_record = {
            **pos,
            "exit_price": float(exit_price),
            "gross_pnl": float(gross_pnl),
            "exit_fee": float(exit_fee),
            "total_fees": float(total_fees),
            "net_pnl": float(net_pnl),
            "outcome": status_label,
            "duration_sec": round(duration_sec, 1),
            "closed_at": now_ts,
            "closed_at_str": now_str,
            "final_balance": round(self.virtual_balance, 4),
        }

        self.trade_history.append(trade_record)
        self.active_position = None

        if self.state_manager:
            self.state_manager.record_closed_trade_db(trade_record)
        self._save_state()

        print(f"\n==================================================")
        print(f"📄 {status_badge} {symbol} {side}")
        print(f"--------------------------------------------------")
        print(f"Entry Price:   ${entry:,.5f} | Exit Price: ${exit_price:,.5f}")
        print(f"Gross PnL:     ${gross_pnl:+,.4f} USDT")
        print(f"Total Fees:    ${total_fees:,.4f} USDT (Round-Trip)")
        print(f"Net Realized:  ${net_pnl:+,.4f} USDT (ROI: {(net_pnl/pos['notional_value'])*100:+.2f}%)")
        print(f"New Wallet:    ${self.virtual_balance:,.2f} USDT")
        print(f"Duration:      {duration_sec:.1f}s")
        print(f"==================================================\n")

        # Append to CSV trade journal
        try:
            log_params = {
                "symbol": symbol,
                "side": side,
                "entry_price": entry,
                "sl_price": pos["sl_price"],
                "tp_price": pos["tp_price"],
                "quantity": qty,
                "effective_sl_distance": pos["sl_distance"],
                "tp_distance": pos["tp_distance"],
                "rr_ratio": f"1:{pos['rr_ratio']:.1f}",
                "account_balance": self.virtual_balance,
                "account_equity": self.virtual_balance,
                "risk_usd": pos["sl_distance"] * qty,
                "distance_pct": (pos["sl_distance"] / entry) * 100.0,
                "tp_distance_pct": (pos["tp_distance"] / entry) * 100.0,
                "applied_leverage": pos["applied_leverage"],
            }
            trade_logger.log_trade(
                log_params,
                mode="PAPER",
                status=f"{status_label} (Net PnL: ${net_pnl:+.4f})",
                log_filepath=self.log_filepath,
            )
        except Exception as e:
            logger.error(f"Failed to append paper trade to CSV journal: {e}")

        return trade_record

    def get_performance_summary(self) -> Dict[str, Any]:
        """Calculates cumulative performance metrics across all paper trades."""
        total_trades = len(self.trade_history)
        if total_trades == 0:
            return {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "total_net_pnl": 0.0,
                "roi_pct": 0.0,
                "virtual_balance": self.virtual_balance,
            }

        wins = sum(1 for t in self.trade_history if t["net_pnl"] > 0)
        losses = sum(1 for t in self.trade_history if t["net_pnl"] <= 0)
        total_net_pnl = sum(t["net_pnl"] for t in self.trade_history)
        win_rate = (wins / total_trades) * 100.0
        roi_pct = ((self.virtual_balance - self.initial_balance) / self.initial_balance) * 100.0

        return {
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "win_rate": round(win_rate, 2),
            "total_net_pnl": round(total_net_pnl, 4),
            "roi_pct": round(roi_pct, 2),
            "virtual_balance": round(self.virtual_balance, 2),
        }
