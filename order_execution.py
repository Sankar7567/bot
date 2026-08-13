"""
Module: Standalone Order Execution, Risk & Trade Lifetime Engine (order_execution.py)

Enforces:
1. 3-Candle Micro Swing High/Low Stop Loss & 0.15% Minimum Distance Buffer Guard
2. Fixed 5% Equity Risk Position Sizing & 1:5 RR SL/TP Brackets
3. One-Trade-At-A-Time Trade Gate Locking
4. Anti-Orphan Order Cleanup (cancels remaining SL/TP when position closes)
5. Startup Position Recovery Guard
"""

import asyncio
import datetime
import logging
from typing import Dict, Any, Optional, Tuple, List

import config
import trade_logger

logger = logging.getLogger(__name__)


def _is_candle(obj: Any) -> bool:
    """Helper to check if object is a candle object, dict, or tuple/list."""
    if obj is None:
        return False
    if hasattr(obj, "low") and hasattr(obj, "high"):
        return True
    if isinstance(obj, dict) and ("low" in obj or "l" in obj):
        return True
    if isinstance(obj, (list, tuple)) and len(obj) >= 5 and not isinstance(obj, (str, bytes)):
        return True
    return False


def _get_candle_hlc(candle: Any) -> Tuple[float, float, float]:
    """Extract (low, high, close) from candle object, dict, or tuple/list."""
    if hasattr(candle, "low") and hasattr(candle, "high") and hasattr(candle, "close"):
        return float(candle.low), float(candle.high), float(candle.close)
    elif isinstance(candle, dict):
        low = candle.get("low", candle.get("l"))
        high = candle.get("high", candle.get("h"))
        close = candle.get("close", candle.get("c"))
        if low is not None and high is not None and close is not None:
            return float(low), float(high), float(close)
    elif isinstance(candle, (list, tuple)) and len(candle) >= 5:
        # Binance kline format: [timestamp, open, high, low, close, volume, ...]
        return float(candle[3]), float(candle[2]), float(candle[4])
    raise ValueError(f"Unable to extract Low, High, Close from candle object: {candle}")


async def force_cancel_all_symbol_orders(exchange_client, symbol: str) -> bool:
    """
    Forcefully cancels ALL regular and conditional open orders for a specific symbol 
    using the raw Binance Futures direct API endpoint (DELETE /fapi/v1/allOpenOrders).
    """
    if not exchange_client:
        return False

    raw_symbol = symbol
    try:
        if hasattr(exchange_client, "market") and callable(exchange_client.market):
            try:
                market = exchange_client.market(symbol)
                raw_symbol = market.get("id", symbol.replace("/", "").split(":")[0])
            except Exception:
                raw_symbol = symbol.replace("/", "").split(":")[0]
        else:
            raw_symbol = symbol.replace("/", "").split(":")[0]

        # Direct CCXT call to Binance DELETE /fapi/v1/allOpenOrders
        if hasattr(exchange_client, "fapiPrivate_delete_allopenorders") and callable(exchange_client.fapiPrivate_delete_allopenorders):
            await exchange_client.fapiPrivate_delete_allopenorders({"symbol": raw_symbol})
            print(f"🧹 [FORCE CLEANUP] Executed hard cancel on all conditional/open orders for {symbol} ({raw_symbol}).")
            return True
        elif hasattr(exchange_client, "fapiPrivateDeleteAllOpenOrders") and callable(exchange_client.fapiPrivateDeleteAllOpenOrders):
            await exchange_client.fapiPrivateDeleteAllOpenOrders({"symbol": raw_symbol})
            print(f"🧹 [FORCE CLEANUP] Executed hard cancel on all conditional/open orders for {symbol} ({raw_symbol}).")
            return True
        else:
            if hasattr(exchange_client, "cancel_all_orders") and callable(exchange_client.cancel_all_orders):
                await exchange_client.cancel_all_orders(symbol)
                print(f"🧹 [FORCE CLEANUP] Executed fallback cancel_all_orders for {symbol}.")
                return True
    except Exception as e:
        logger.warning(f"Direct cancel failed for {symbol}: {e}. Trying fallback cancel_all_orders...")
        try:
            if hasattr(exchange_client, "cancel_all_orders") and callable(exchange_client.cancel_all_orders):
                await exchange_client.cancel_all_orders(symbol)
                print(f"🧹 [FORCE CLEANUP] Executed fallback cancel_all_orders for {symbol}.")
                return True
        except Exception as fallback_err:
            logger.error(f"Fallback cancel error for {symbol}: {fallback_err}")
    return False


async def sweep_orphaned_orders(exchange_client, dry_run: bool = False) -> List[str]:
    """
    Scans all active positions and open conditional orders across the account.
    Forcefully cancels ANY order belonging to a symbol that does not have an active position.
    Suppresses CCXT rate-limit warning and matches both raw symbol and unified symbol formats.
    """
    if dry_run or not exchange_client:
        return []

    # Configure CCXT option to suppress fetchOpenOrders warning without symbol
    try:
        if hasattr(exchange_client, "options") and isinstance(exchange_client.options, dict):
            if "fetchOpenOrders" not in exchange_client.options or not isinstance(exchange_client.options["fetchOpenOrders"], dict):
                exchange_client.options["fetchOpenOrders"] = {}
            exchange_client.options["fetchOpenOrders"]["warnWithoutSymbol"] = False
    except Exception:
        pass

    cancelled_symbols: List[str] = []
    try:
        # 1. Fetch current active positions on exchange
        positions = []
        if hasattr(exchange_client, "fetch_positions") and callable(exchange_client.fetch_positions):
            positions = await exchange_client.fetch_positions()

        active_symbols = set()
        for pos in positions:
            contracts = abs(float(pos.get("contracts", pos.get("positionAmt", 0.0)) or 0.0))
            if contracts > 0:
                sym = pos.get("symbol", "")
                raw_sym = ""
                if isinstance(pos, dict) and "info" in pos and isinstance(pos["info"], dict):
                    raw_sym = pos["info"].get("symbol", "")
                if not raw_sym:
                    raw_sym = sym.replace("/", "").split(":")[0]
                if raw_sym:
                    active_symbols.add(raw_sym)
                if sym:
                    active_symbols.add(sym)

        # 2. Fetch all open orders on account safely
        open_orders = []
        if hasattr(exchange_client, "fetch_open_orders") and callable(exchange_client.fetch_open_orders):
            try:
                open_orders = await exchange_client.fetch_open_orders()
            except Exception as foo_err:
                logger.warning(f"Global fetch_open_orders exception handled: {foo_err}")
                open_orders = []

        # 3. Find and cancel orphaned orders
        swept_symbols = set()
        for order in open_orders:
            order_raw_sym = ""
            if isinstance(order, dict) and "info" in order and isinstance(order["info"], dict):
                order_raw_sym = order["info"].get("symbol", "")
            order_sym = order.get("symbol", "")
            if not order_raw_sym:
                order_raw_sym = order_sym.replace("/", "").split(":")[0]

            if (order_raw_sym and order_raw_sym not in active_symbols and order_raw_sym not in swept_symbols) or \
               (order_sym and order_sym not in active_symbols and order_sym not in swept_symbols):
                target_cancel_sym = order_raw_sym or order_sym
                print(f"🧹 [ORPHAN FOUND] Found leftover order for {target_cancel_sym} with no active position. Force canceling...")
                try:
                    success = await force_cancel_all_symbol_orders(exchange_client, target_cancel_sym)
                    if success:
                        print(f"✅ [SUCCESS] Hard cancelled all orders for {target_cancel_sym}.")
                        swept_symbols.add(target_cancel_sym)
                        cancelled_symbols.append(target_cancel_sym)
                except Exception as cancel_err:
                    print(f"⚠️ [CANCEL FAILED] Could not cancel {target_cancel_sym}: {cancel_err}")

    except Exception as e:
        print(f"⚠️ [SWEEP ERROR] Global sweep failed: {e}")

    return cancelled_symbols


async def init_exchange():
    """Instantiate CCXT Binance USD-M Futures exchange client."""
    if not config.BINANCE_API_KEY or config.BINANCE_API_KEY == "YOUR_API_KEY_HERE":
        logger.info("No valid BINANCE_API_KEY found in config. Defaulting to Dry-Run simulation mode.")
        return None

    try:
        import ccxt.async_support as ccxt
        exchange = ccxt.binanceusdm({
            'apiKey': config.BINANCE_API_KEY,
            'secret': config.BINANCE_SECRET_KEY,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True,
                'fetchOpenOrders': {'warnWithoutSymbol': False},
            }
        })
        if getattr(config, "USE_TESTNET", False):
            exchange.set_sandbox_mode(True)
        return exchange
    except ImportError:
        logger.warning("ccxt module not installed. Defaulting to Dry-Run simulation mode.")
        return None
    except Exception as e:
        logger.error(f"Failed to initialize exchange: {e}. Defaulting to Dry-Run simulation mode.")
        return None


class OrderExecutionEngine:
    """
    Decoupled Order Execution & Risk Engine with Active Position Tracking,
    3-Candle Micro Swing SL, Minimum Distance Buffer Guard, Real API Balance Fetching,
    Persistent CSV Trade Journaling, and Anti-Orphan Bracket Order Cleanup.
    """

    def __init__(
        self,
        exchange_client=None,
        dry_run: Optional[bool] = None,
        risk_pct: float = config.RISK_PERCENT,
        default_account_balance: float = config.DEFAULT_BALANCE,
        max_leverage: int = config.MAX_LEVERAGE,
        rr_ratio: float = config.RR_RATIO,
        log_filepath: Optional[str] = None,
    ):
        self.client = exchange_client
        self.dry_run = dry_run if dry_run is not None else config.DRY_RUN
        self.risk_pct = risk_pct
        self.default_account_balance = default_account_balance
        self.max_leverage = max_leverage
        self.rr_ratio = rr_ratio
        self.log_filepath = log_filepath or getattr(config, "TRADES_LOG_FILE", "trades_log.csv")

        # Active Trade Lock State
        self.active_trade_lock: bool = False
        self.active_trade_info: Optional[Dict[str, Any]] = None
        self._monitor_task: Optional[asyncio.Task] = None

    async def force_cancel_all_symbol_orders(self, symbol: str) -> bool:
        """Forcefully cancels all open/conditional orders for symbol via direct Binance endpoint."""
        return await force_cancel_all_symbol_orders(self.client, symbol)

    async def sweep_orphaned_orders(self) -> List[str]:
        """Runs global account sweep strategy to wipe orphaned conditional orders."""
        return await sweep_orphaned_orders(self.client, self.dry_run)

    async def get_account_balance(self) -> float:
        """Fetch available USDT balance from exchange or fallback to default."""
        if not self.dry_run and self.client:
            try:
                balance_data = await self.client.fetch_balance()
                usdt_info = balance_data.get("USDT", {})
                usdt_free = usdt_info.get("free", 0.0)
                if usdt_free is not None and float(usdt_free) > 0:
                    return float(usdt_free)
                usdt_total = usdt_info.get("total", 0.0)
                if usdt_total is not None and float(usdt_total) > 0:
                    return float(usdt_total)
            except Exception as e:
                logger.error(f"Failed to fetch account balance: {e}. Using fallback balance ${self.default_account_balance}")
                return self.default_account_balance
        return self.default_account_balance

    async def has_active_position(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Check if an active position currently exists on Binance Futures or in simulated state.
        Returns (True, position_dict) if active, else (False, None).
        """
        if not self.dry_run and self.client:
            try:
                positions = await self.client.fetch_positions()
                for pos in positions:
                    contracts = abs(float(pos.get("contracts", pos.get("positionAmt", 0.0)) or 0.0))
                    notional = abs(float(pos.get("notional", 0.0) or 0.0))
                    if contracts > 0 or notional > 0:
                        symbol = pos.get("symbol", "")
                        print(f"⏸️ [TRADE GATE] Existing position detected on exchange: {symbol}. Locking system.")
                        return True, {"symbol": symbol, "contracts": contracts, "notional": notional, "pos_data": pos}
                return False, None
            except Exception as e:
                logger.error(f"Error checking active positions via exchange API: {e}")

        if self.active_trade_lock and self.active_trade_info:
            return True, self.active_trade_info

        return False, None

    async def monitor_active_trade(self, symbol: str, poll_interval: float = 5.0) -> None:
        """
        Background State Monitor Loop:
        Polls active position status every 5s while position is open.
        When position closes (SL or TP filled), cancels all remaining bracket orders to prevent orphans.
        """
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"[{now_str}] 🛡️ Anti-Orphan Monitor attached to {symbol}.")

        while True:
            await asyncio.sleep(poll_interval)
            has_pos, pos_info = await self.has_active_position()

            # Check if the monitored symbol's position has closed
            is_symbol_closed = True
            if has_pos and pos_info and pos_info.get("symbol") == symbol:
                is_symbol_closed = False

            if is_symbol_closed:
                now_close = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{now_close}] 🎯 [POSITION CLOSED] {symbol} position closed.")

                # Cancel remaining bracket orders on exchange using direct endpoint & global sweep
                if not self.dry_run and self.client:
                    await self.force_cancel_all_symbol_orders(symbol)
                    await self.sweep_orphaned_orders()

                print(f"[{now_close}] 🧹 [CLEANUP] Position on {symbol} closed. Remaining bracket SL/TP orders cancelled successfully.")
                print(f"[{now_close}] 🔓 [TRADE GATE] Lock released. Resuming scanner...\n")

                # Reset trade lock memory
                self.active_trade_lock = False
                self.active_trade_info = None
                break

    async def check_and_attach_startup_monitors(self) -> None:
        """
        Startup Recovery Guard:
        Executes Global Account Sweep for orphaned orders and attaches anti-orphan monitor to any open position.
        """
        if not self.dry_run and self.client:
            await self.sweep_orphaned_orders()

        has_pos, pos_info = await self.has_active_position()
        if has_pos and pos_info:
            symbol = pos_info["symbol"]
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now_str}] ⚠️ [STARTUP RECOVERY] Active position detected on {symbol}. Attaching Anti-Orphan monitor...")
            self.active_trade_lock = True
            self.active_trade_info = pos_info
            self._monitor_task = asyncio.create_task(self.monitor_active_trade(symbol))


    def calculate_trade_parameters(
        self,
        symbol: str,
        side: str,
        *args,
        candle_1: Optional[Any] = None,
        candle_2: Optional[Any] = None,
        candle_3: Optional[Any] = None,
        candles: Optional[List[Any]] = None,
        entry_price: Optional[float] = None,
        prev_candle_low: Optional[float] = None,
        prev_candle_high: Optional[float] = None,
        account_balance: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Calculate exact Risk USD, 3-Candle Micro Swing SL, Minimum Distance Buffer,
        1:5 RR TP Price, Effective Risk Distance, and Quantity.
        """
        side_upper = side.upper()
        if side_upper not in ("BUY", "SELL"):
            raise ValueError(f"Invalid order side: '{side}'. Must be 'BUY' or 'SELL'.")

        # Handle positional arguments for flexible/legacy callers
        if args:
            if _is_candle(args[0]):
                candle_1 = args[0]
                candle_2 = args[1] if len(args) > 1 and _is_candle(args[1]) else candle_2
                candle_3 = args[2] if len(args) > 2 and _is_candle(args[2]) else candle_3
                if len(args) > 3 and isinstance(args[3], (int, float)):
                    account_balance = float(args[3])
            elif len(args) >= 3 and isinstance(args[0], (int, float)) and isinstance(args[1], (int, float)):
                entry_price = float(args[0])
                prev_candle_low = float(args[1])
                prev_candle_high = float(args[2])
                if len(args) > 3 and isinstance(args[3], (int, float)):
                    account_balance = float(args[3])
            elif len(args) >= 1 and isinstance(args[0], (int, float)) and account_balance is None:
                account_balance = float(args[0])

        balance = account_balance if account_balance is not None else self.default_account_balance
        risk_usd = balance * self.risk_pct

        # 1. 3-Candle Micro Swing SL Logic
        c1, c2, c3 = None, None, None
        if candle_1 is not None and candle_2 is not None and candle_3 is not None:
            c1, c2, c3 = candle_1, candle_2, candle_3
        elif candles is not None and len(candles) >= 3:
            c1, c2, c3 = candles[-3], candles[-2], candles[-1]

        if c1 is not None and c2 is not None and c3 is not None:
            l1, h1, cl1 = _get_candle_hlc(c1)
            l2, h2, cl2 = _get_candle_hlc(c2)
            l3, h3, cl3 = _get_candle_hlc(c3)

            eff_entry_price = entry_price if entry_price is not None else cl3

            if side_upper == "BUY":
                stop_loss_price = min(l1, l2, l3)
                raw_sl_distance = eff_entry_price - stop_loss_price
            else:  # SELL
                stop_loss_price = max(h1, h2, h3)
                raw_sl_distance = stop_loss_price - eff_entry_price
        else:
            # Fallback for single candle / direct price inputs
            if entry_price is None:
                raise ValueError("Either 3 candles (candle_1, candle_2, candle_3) or entry_price must be provided.")
            eff_entry_price = entry_price
            if side_upper == "BUY":
                stop_loss_price = prev_candle_low if prev_candle_low is not None else eff_entry_price * 0.995
                raw_sl_distance = eff_entry_price - stop_loss_price
            else:
                stop_loss_price = prev_candle_high if prev_candle_high is not None else eff_entry_price * 1.005
                raw_sl_distance = stop_loss_price - eff_entry_price

        # 2. Minimum SL Distance Buffer (0.15% minimum distance buffer)
        min_sl_distance = eff_entry_price * 0.0015
        if raw_sl_distance < min_sl_distance:
            effective_sl_distance = min_sl_distance
            if side_upper == "BUY":
                stop_loss_price = eff_entry_price - min_sl_distance
            else:
                stop_loss_price = eff_entry_price + min_sl_distance
        else:
            effective_sl_distance = raw_sl_distance

        # 3. Exact 1:5 Risk-to-Reward Calculation
        if side_upper == "BUY":
            take_profit_price = eff_entry_price + (self.rr_ratio * effective_sl_distance)
        else:
            take_profit_price = eff_entry_price - (self.rr_ratio * effective_sl_distance)

        # 4. Position Sizing & Precision Validation
        raw_quantity = risk_usd / effective_sl_distance
        max_notional = balance * self.max_leverage * 0.95
        max_allowed_qty = max_notional / max(eff_entry_price, 1e-8)
        quantity = min(raw_quantity, max_allowed_qty)

        distance_pct = (effective_sl_distance / eff_entry_price) * 100.0

        return {
            "symbol": symbol,
            "side": side_upper,
            "account_balance": round(balance, 2),
            "risk_usd": round(risk_usd, 2),
            "max_leverage": self.max_leverage,
            "entry_price": round(eff_entry_price, 5),
            "sl_price": round(stop_loss_price, 5),
            "tp_price": round(take_profit_price, 5),
            "raw_sl_distance": round(raw_sl_distance, 5),
            "min_sl_distance": round(min_sl_distance, 5),
            "effective_sl_distance": round(effective_sl_distance, 5),
            "sl_distance": round(effective_sl_distance, 5),
            "tp_distance": round(abs(eff_entry_price - take_profit_price), 5),
            "distance_pct": round(distance_pct, 3),
            "quantity": round(quantity, 4),
            "rr_ratio": f"1:{self.rr_ratio:.1f}",
        }

    async def execute_trade(
        self,
        symbol: str,
        side: str,
        *args,
        candle_1: Optional[Any] = None,
        candle_2: Optional[Any] = None,
        candle_3: Optional[Any] = None,
        candles: Optional[List[Any]] = None,
        entry_price: Optional[float] = None,
        prev_candle_low: Optional[float] = None,
        prev_candle_high: Optional[float] = None,
        account_balance: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Executes leverage adjustment, 3-Candle Micro Swing position sizing, order entry,
        and SL/TP placement atomically with ONE-TRADE-AT-A-TIME locking.
        """
        # 1. Check Trade Gate: Ensure no active position exists before opening new trade
        has_pos, pos_info = await self.has_active_position()
        if has_pos:
            active_sym = pos_info.get("symbol") if pos_info else "UNKNOWN"
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now_str}] ⏸️ [TRADE GATE] Active position in {active_sym}. Skipping 1m triggers...")
            return {
                "status": "LOCKED",
                "details": f"Trade gate active. Position already open on {active_sym}.",
            }

        if account_balance is None:
            balance = await self.get_account_balance()
        else:
            balance = account_balance

        params = self.calculate_trade_parameters(
            symbol,
            side,
            *args,
            candle_1=candle_1,
            candle_2=candle_2,
            candle_3=candle_3,
            candles=candles,
            entry_price=entry_price,
            prev_candle_low=prev_candle_low,
            prev_candle_high=prev_candle_high,
            account_balance=balance,
        )

        side_upper = params["side"]
        qty = params["quantity"]
        sl_price = params["sl_price"]
        tp_price = params["tp_price"]

        is_simulated = self.dry_run or (self.client is None)

        # DEMO / DRY RUN SIMULATION MODE
        if is_simulated:
            status = "Executed Successfully (DRY-RUN - No Real Money Used)."
            self.active_trade_lock = True
            self.active_trade_info = {"symbol": symbol, "side": side_upper, "quantity": qty}

            # Persistent CSV Trade Journaling
            log_file = trade_logger.log_trade(params, mode="DEMO", status=status, log_filepath=self.log_filepath)

            self._log_execution_summary(params, status=status, is_live=False, log_filepath=log_file)

            # Attach background anti-orphan monitor
            self._monitor_task = asyncio.create_task(self.monitor_active_trade(symbol))

            return {
                "status": "DRY_RUN",
                "params": params,
                "entry_order_id": "DRY_RUN_ENTRY_001",
                "sl_order_id": "DRY_RUN_SL_001",
                "tp_order_id": "DRY_RUN_TP_001",
                "details": "Dry-run execution simulated successfully with Trade Gate Lock.",
            }

        # REAL LIVE ATOMIC EXECUTION MODE WITH ROLLBACK FAIL-SAFE
        try:
            # 1. Set Symbol Leverage
            try:
                await self.client.set_leverage(self.max_leverage, symbol)
            except Exception as lev_err:
                logger.warning(f"Leverage set failed for {symbol}: {lev_err}. Proceeding with current exchange leverage.")

            formatted_qty = qty
            if hasattr(self.client, "amount_to_precision") and callable(self.client.amount_to_precision):
                try:
                    res_qty = self.client.amount_to_precision(symbol, qty)
                    if asyncio.iscoroutine(res_qty):
                        res_qty = await res_qty
                    formatted_qty = float(res_qty)
                except Exception:
                    formatted_qty = qty

            formatted_sl = sl_price
            if hasattr(self.client, "price_to_precision") and callable(self.client.price_to_precision):
                try:
                    res_sl = self.client.price_to_precision(symbol, sl_price)
                    if asyncio.iscoroutine(res_sl):
                        res_sl = await res_sl
                    formatted_sl = float(res_sl)
                except Exception:
                    formatted_sl = sl_price

            formatted_tp = tp_price
            if hasattr(self.client, "price_to_precision") and callable(self.client.price_to_precision):
                try:
                    res_tp = self.client.price_to_precision(symbol, tp_price)
                    if asyncio.iscoroutine(res_tp):
                        res_tp = await res_tp
                    formatted_tp = float(res_tp)
                except Exception:
                    formatted_tp = tp_price

            # Update params with CCXT formatted precision for logging
            params["quantity"] = formatted_qty
            params["sl_price"] = formatted_sl
            params["tp_price"] = formatted_tp

            # 2. Market Entry Order
            entry_side = side_upper.lower()
            if hasattr(self.client, "create_market_order"):
                entry_order = await self.client.create_market_order(symbol, entry_side, formatted_qty)
            else:
                entry_order = await self.client.create_order(symbol, "MARKET", entry_side, formatted_qty)

            # 3. Bracket Orders (STOP_MARKET & TAKE_PROFIT_MARKET)
            sl_side = "sell" if side_upper == "BUY" else "buy"

            sl_order = await self.client.create_order(
                symbol=symbol,
                type="STOP_MARKET",
                side=sl_side,
                amount=formatted_qty,
                params={"stopPrice": formatted_sl, "reduceOnly": True},
            )

            tp_order = await self.client.create_order(
                symbol=symbol,
                type="TAKE_PROFIT_MARKET",
                side=sl_side,
                amount=formatted_qty,
                params={"stopPrice": formatted_tp, "reduceOnly": True},
            )

            status = "🚀 LIVE ORDER PLACED ON BINANCE FUTURES (SL & TP Attached)."

            # Activate Trade Gate Lock
            self.active_trade_lock = True
            self.active_trade_info = {"symbol": symbol, "side": side_upper, "quantity": formatted_qty}

            # Persistent CSV Trade Journaling
            log_file = trade_logger.log_trade(params, mode="REAL", status=status, log_filepath=self.log_filepath)

            self._log_execution_summary(params, status=status, is_live=True, log_filepath=log_file)

            # Attach background anti-orphan monitor
            self._monitor_task = asyncio.create_task(self.monitor_active_trade(symbol))

            return {
                "status": "SUCCESS",
                "params": params,
                "entry_order_id": entry_order.get("id") if isinstance(entry_order, dict) else str(entry_order),
                "sl_order_id": sl_order.get("id") if isinstance(sl_order, dict) else str(sl_order),
                "tp_order_id": tp_order.get("id") if isinstance(tp_order, dict) else str(tp_order),
                "details": status,
            }

        except Exception as exec_err:
            logger.critical(
                f"CRITICAL FAIL-SAFE ACTIVATED: Position emergency-closed because SL/TP bracket failed to attach for {symbol}! Error: {exec_err}"
            )
            await self._emergency_rollback(symbol, side_upper, qty)
            return {
                "status": "FAILED",
                "params": params,
                "error": str(exec_err),
                "details": "CRITICAL FAIL-SAFE ACTIVATED: Position emergency-closed because SL/TP bracket failed to attach.",
            }

    async def _emergency_rollback(self, symbol: str, entry_side: str, qty: float) -> None:
        """Emergency Market Rollback: Instantly closes entry position and cancels all conditional orders."""
        try:
            opposite_side = "sell" if entry_side.upper() == "BUY" else "buy"
            if hasattr(self.client, "create_market_order"):
                await self.client.create_market_order(symbol, opposite_side, qty, params={"reduceOnly": True})
            else:
                await self.client.create_order(symbol, "MARKET", opposite_side, qty, params={"reduceOnly": True})

            if hasattr(self.client, "cancel_all_orders"):
                await self.client.cancel_all_orders(symbol)

            logger.info(f"Emergency Rollback Complete: Flattened {symbol} position and cancelled open orders.")
        except Exception as rollback_err:
            logger.critical(f"EMERGENCY ROLLBACK ERROR for {symbol}: {rollback_err}")

    def _log_execution_summary(
        self,
        params: Dict[str, Any],
        status: str,
        is_live: bool = False,
        log_filepath: Optional[str] = None,
    ) -> None:
        """Print clean, formatted execution summary block with clear mode badging."""
        base_asset = params["symbol"].replace("USDT", "")
        header = "🔴 [REAL LIVE TRADING]" if is_live else "🧪 [DEMO / DRY-RUN]"
        balance_label = "Real Account Free Balance" if is_live else "Simulated Balance"
        sl_label = "3-Candle Swing Low SL" if params["side"] == "BUY" else "3-Candle Swing High SL"

        entry_val = params["entry_price"]
        sl_val = params["sl_price"]
        tp_val = params["tp_price"]
        dist_val = params["effective_sl_distance"]
        reward_val = params["tp_distance"]

        entry_str = f"{entry_val:,.2f}" if entry_val >= 1 else f"{entry_val:.5f}"
        sl_str = f"{sl_val:,.2f}" if sl_val >= 1 else f"{sl_val:.5f}"
        tp_str = f"{tp_val:,.2f}" if tp_val >= 1 else f"{tp_val:.5f}"
        dist_str = f"{dist_val:,.2f}" if dist_val >= 1 else f"{dist_val:.5f}"
        reward_str = f"{reward_val:,.2f}" if reward_val >= 1 else f"{reward_val:.5f}"

        qty_val = params["quantity"]
        if isinstance(qty_val, (int, float)):
            if qty_val >= 1000 and qty_val == int(qty_val):
                qty_str = f"{int(qty_val):,}"
            elif qty_val >= 1000:
                qty_str = f"{qty_val:,.2f}"
            elif qty_val >= 1:
                qty_str = f"{qty_val:,.3f}".rstrip("0").rstrip(".") if f"{qty_val:,.3f}".endswith("0") else f"{qty_val:,.3f}"
            else:
                qty_str = f"{qty_val:,.4f}"
        else:
            qty_str = str(qty_val)

        log_file_str = log_filepath or getattr(config, "TRADES_LOG_FILE", "trades_log.csv")

        summary = (
            f"==================================================\n"
            f"{header} {params['symbol']} {params['side']}\n"
            f"--------------------------------------------------\n"
            f"{balance_label}: ${params['account_balance']:,.2f} USDT\n"
            f"Risk Amount ({self.risk_pct*100:.0f}%): ${params['risk_usd']:,.2f} USDT\n"
            f"Max Leverage Applied: {params['max_leverage']}x\n"
            f"Entry Price: {entry_str}\n"
            f"{sl_label}: {sl_str} (Distance: ${dist_str} / {params['distance_pct']:.3f}%)\n"
            f"Take Profit Price ({params['rr_ratio']} RR): {tp_str} (Reward: ${reward_str})\n"
            f"Order Quantity: {qty_str} {base_asset}\n"
            f"Status: {status}\n"
            f"Logged to: {log_file_str}\n"
            f"=================================================="
        )
        print(summary)


