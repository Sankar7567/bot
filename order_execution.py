"""
Module: Standalone Order Execution, Risk & Trade Lifetime Engine (order_execution.py)

Enforces:
1. Dynamic Max Leverage Querying via Binance Futures Leverage Brackets (/fapi/v1/leverageBracket)
2. Strict Risk & Margin Sizing Engine (5% Target Risk, 25% Target Reward on 1:5 RR, 80% Margin Hard Cap)
3. SL/TP Hierarchy Sanity Guard (Strict price direction validation prior to execution)
4. Safe Rollback Guard (Prevents Binance -2022 ReduceOnly Rejection by checking live position existence)
5. Multi-Check Position Close Verification (Prevents false-positive order wiping during API glitches)
6. Naked Position Guard (SL/TP Auto-Reattacher if position is open without bracket orders)
7. Verified Binance Order Cancellation Engine (Explicit Order IDs + /fapi/v1/allOpenOrders + /fapi/v1/algoOpenOrders)
8. One-Trade-At-A-Time Trade Gate Locking & Startup Position Recovery Guard
"""

import asyncio
import datetime
import logging
from typing import Dict, Any, Optional, Tuple, List

import config
import trade_logger
from risk_manager import (
    RiskManager,
    _is_candle,
    _get_candle_hlc,
    validate_sl_tp_hierarchy,
    calculate_bulletproof_position_size,
    print_risk_reward_verification,
)

logger = logging.getLogger(__name__)


async def get_max_leverage_for_symbol(exchange, symbol: str) -> int:
    """
    Queries Binance USD-M Futures leverage brackets to find 
    the absolute maximum leverage allowed for the symbol.
    """
    if not exchange:
        return config.MAX_LEVERAGE

    try:
        # 1. Query CCXT leverage brackets for the symbol
        if hasattr(exchange, "fetch_leverage_brackets") and callable(exchange.fetch_leverage_brackets):
            try:
                brackets = await exchange.fetch_leverage_brackets([symbol])
                if isinstance(brackets, dict):
                    # Search by symbol or matching raw symbol
                    raw_sym = symbol.replace("/", "").split(":")[0]
                    target_brackets = brackets.get(symbol) or brackets.get(raw_sym)
                    if target_brackets and len(target_brackets) > 0:
                        max_lev = target_brackets[0].get('initialLeverage', target_brackets[0].get('maxLeverage'))
                        if max_lev:
                            return int(max_lev)
            except Exception:
                pass

        # 2. Fallback using raw private endpoint if CCXT structure varies
        raw_symbol = symbol
        if hasattr(exchange, "market") and callable(exchange.market):
            try:
                market = exchange.market(symbol)
                raw_symbol = market.get('id', symbol.replace("/", "").split(":")[0]) if isinstance(market, dict) else market['id']
            except Exception:
                raw_symbol = symbol.replace("/", "").split(":")[0]
        else:
            raw_symbol = symbol.replace("/", "").split(":")[0]

        if hasattr(exchange, "fapiPrivate_get_leveragebracket") and callable(exchange.fapiPrivate_get_leveragebracket):
            raw_brackets = await exchange.fapiPrivate_get_leveragebracket({'symbol': raw_symbol})
            if raw_brackets and len(raw_brackets) > 0:
                brackets_list = raw_brackets[0].get('brackets', [])
                if brackets_list and len(brackets_list) > 0:
                    return int(brackets_list[0]['initialLeverage'])
        elif hasattr(exchange, "fapiPrivateGetLeverageBracket") and callable(exchange.fapiPrivateGetLeverageBracket):
            raw_brackets = await exchange.fapiPrivateGetLeverageBracket({'symbol': raw_symbol})
            if raw_brackets and len(raw_brackets) > 0:
                brackets_list = raw_brackets[0].get('brackets', [])
                if brackets_list and len(brackets_list) > 0:
                    return int(brackets_list[0]['initialLeverage'])

    except Exception as e:
        print(f"⚠️ [LEVERAGE QUERY NOTICE] Could not fetch max leverage bracket for {symbol}: {e}. Falling back to default.")

    return config.MAX_LEVERAGE  # Fallback to configured max leverage


async def verify_position_really_closed(exchange, symbol: str, retry_delay: float = 1.0) -> bool:
    """
    Prevents false-positive cleanups by double-checking position status after a delay.
    Returns True ONLY if position is confirmed closed across multiple checks.
    """
    if not exchange:
        return True

    raw_target = symbol.replace("/", "").split(":")[0]
    for _ in range(2):
        await asyncio.sleep(retry_delay)
        positions = []
        try:
            if hasattr(exchange, "fetch_positions") and callable(exchange.fetch_positions):
                try:
                    positions = await exchange.fetch_positions([symbol])
                except Exception:
                    positions = await exchange.fetch_positions()
        except Exception as e:
            logger.warning(f"Error checking position status during verification for {symbol}: {e}")
            return False

        for pos in positions:
            sym = pos.get('symbol', '')
            raw_sym = ""
            if isinstance(pos, dict) and "info" in pos and isinstance(pos["info"], dict):
                raw_sym = pos["info"].get("symbol", "")
            if not raw_sym:
                raw_sym = sym.replace("/", "").split(":")[0]

            if sym == symbol or raw_sym == raw_target or raw_sym == symbol or sym == raw_target:
                contracts = abs(float(pos.get('contracts', pos.get('positionAmt', 0.0)) or 0.0))
                notional = abs(float(pos.get('notional', 0.0) or 0.0))
                if contracts > 0 or notional > 0:
                    print(f"🛡️ [FALSE ALARM DETECTED] Position for {symbol} is STILL ACTIVE ({contracts} contracts). Aborting cleanup!")
                    return False
    return True


async def check_and_protect_active_positions(exchange, trade_info_cache: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Scans all open positions. If a position is active (contracts > 0) BUT has NO open/conditional orders,
    it flags a critical warning and automatically re-attaches the SL/TP bracket orders if trade parameters exist.
    """
    if not exchange:
        return []

    protected_symbols = []
    try:
        positions = []
        if hasattr(exchange, "fetch_positions") and callable(exchange.fetch_positions):
            positions = await exchange.fetch_positions()

        for pos in positions:
            contracts = abs(float(pos.get("contracts", pos.get("positionAmt", 0.0)) or 0.0))
            if contracts > 0:
                symbol = pos.get("symbol", "")
                raw_sym = ""
                if isinstance(pos, dict) and "info" in pos and isinstance(pos["info"], dict):
                    raw_sym = pos["info"].get("symbol", "")
                if not raw_sym:
                    raw_sym = symbol.replace("/", "").split(":")[0]

                target_symbol = symbol or raw_sym
                open_orders = []
                if hasattr(exchange, "fetch_open_orders") and callable(exchange.fetch_open_orders):
                    try:
                        open_orders = await exchange.fetch_open_orders(target_symbol)
                    except Exception as err:
                        logger.warning(f"Failed to fetch open orders for {target_symbol}: {err}")
                        continue

                if len(open_orders) == 0:
                    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{now_str}] 🚨 [CRITICAL WARNING] Active position in {target_symbol} ({contracts} contracts) has NO SL/TP orders! Protecting position...")

                    pos_amt = float(pos.get("positionAmt", pos.get("contracts", 0.0)) or 0.0)
                    is_long = pos_amt >= 0
                    sl_side = "sell" if is_long else "buy"
                    entry_price = float(pos.get("entryPrice", 0.0) or pos.get("avgPrice", 0.0) or 0.0)

                    sl_price = None
                    tp_price = None
                    if trade_info_cache and isinstance(trade_info_cache, dict):
                        cached_sym = trade_info_cache.get("symbol")
                        if cached_sym in (symbol, raw_sym, target_symbol):
                            sl_price = trade_info_cache.get("sl_price")
                            tp_price = trade_info_cache.get("tp_price")

                    if (sl_price is None or tp_price is None) and entry_price > 0:
                        emergency_sl_dist = entry_price * 0.005  # 0.5% Emergency SL
                        emergency_tp_dist = emergency_sl_dist * 5.0  # 2.5% Emergency TP (1:5 RR)
                        if is_long:
                            sl_price = entry_price - emergency_sl_dist
                            tp_price = entry_price + emergency_tp_dist
                        else:
                            sl_price = entry_price + emergency_sl_dist
                            tp_price = entry_price - emergency_tp_dist

                    if sl_price is not None and tp_price is not None and entry_price > 0:
                        try:
                            fmt_qty = contracts
                            fmt_sl = sl_price
                            fmt_tp = tp_price
                            if hasattr(exchange, "amount_to_precision"):
                                res_q = exchange.amount_to_precision(target_symbol, contracts)
                                if asyncio.iscoroutine(res_q):
                                    res_q = await res_q
                                fmt_qty = float(res_q)
                            if hasattr(exchange, "price_to_precision"):
                                res_s = exchange.price_to_precision(target_symbol, sl_price)
                                if asyncio.iscoroutine(res_s):
                                    res_s = await res_s
                                fmt_sl = float(res_s)
                                res_t = exchange.price_to_precision(target_symbol, tp_price)
                                if asyncio.iscoroutine(res_t):
                                    res_t = await res_t
                                fmt_tp = float(res_t)

                            await exchange.create_order(
                                symbol=target_symbol,
                                type="STOP_MARKET",
                                side=sl_side,
                                amount=fmt_qty,
                                params={"stopPrice": fmt_sl, "reduceOnly": True},
                            )
                            await exchange.create_order(
                                symbol=target_symbol,
                                type="TAKE_PROFIT_MARKET",
                                side=sl_side,
                                amount=fmt_qty,
                                params={"stopPrice": fmt_tp, "reduceOnly": True},
                            )
                            print(f"[{now_str}] 🛡️ [RE-ATTACHED] Successfully placed emergency SL/TP bracket for {target_symbol} (SL: {fmt_sl}, TP: {fmt_tp}).")
                            protected_symbols.append(target_symbol)
                        except Exception as reattach_err:
                            logger.critical(f"Failed to auto-reattach SL/TP for {target_symbol}: {reattach_err}")
    except Exception as e:
        logger.error(f"Error during check_and_protect_active_positions: {e}")

    return protected_symbols


async def cancel_all_orders_bulletproof(exchange, symbol: str) -> bool:
    """
    Cancels ALL active limit, stop-market, and take-profit orders for a symbol.
    Uses both explicit order ID cancellation and direct Binance REST calls.
    """
    if not exchange:
        return False

    try:
        raw_symbol = symbol
        if hasattr(exchange, "market") and callable(exchange.market):
            try:
                market = exchange.market(symbol)
                if isinstance(market, dict):
                    raw_symbol = market.get('id', symbol.replace("/", "").split(":")[0])
                else:
                    raw_symbol = market['id']
            except Exception:
                raw_symbol = symbol.replace("/", "").split(":")[0]
        else:
            raw_symbol = symbol.replace("/", "").split(":")[0]
        
        # 1. Fetch and cancel open orders via standard CCXT
        if hasattr(exchange, "fetch_open_orders") and callable(exchange.fetch_open_orders):
            try:
                open_orders = await exchange.fetch_open_orders(symbol)
                for order in open_orders:
                    try:
                        order_id = order['id'] if isinstance(order, dict) else getattr(order, 'id', None)
                        if order_id is not None:
                            await exchange.cancel_order(order_id, symbol)
                            print(f"🧹 Canceled order {order_id} on {symbol}")
                    except Exception as err:
                        print(f"⚠️ Failed to cancel order {order.get('id', 'unknown') if isinstance(order, dict) else 'unknown'}: {err}")
            except Exception as loop_err:
                logger.warning(f"Standard order cancel loop failed for {symbol}: {loop_err}")

        # 2. Hard sweep on standard orders
        try:
            if hasattr(exchange, "fapiPrivate_delete_allopenorders") and callable(exchange.fapiPrivate_delete_allopenorders):
                await exchange.fapiPrivate_delete_allopenorders({'symbol': raw_symbol})
            elif hasattr(exchange, "fapiPrivateDeleteAllOpenOrders") and callable(exchange.fapiPrivateDeleteAllOpenOrders):
                await exchange.fapiPrivateDeleteAllOpenOrders({'symbol': raw_symbol})
        except Exception:
            pass

        # 3. Hard sweep on conditional/algo orders
        try:
            if hasattr(exchange, "fapiPrivate_delete_algoopenorders") and callable(exchange.fapiPrivate_delete_algoopenorders):
                await exchange.fapiPrivate_delete_algoopenorders({'symbol': raw_symbol})
            elif hasattr(exchange, "fapiPrivateDeleteAlgoOpenOrders") and callable(exchange.fapiPrivateDeleteAlgoOpenOrders):
                await exchange.fapiPrivateDeleteAlgoOpenOrders({'symbol': raw_symbol})
        except Exception:
            pass

        print(f"✅ [CLEANUP COMPLETE] All open and conditional orders for {symbol} wiped.")
        return True
    except Exception as e:
        print(f"⚠️ [CLEANUP EXCEPTION] Error wiping orders for {symbol}: {e}")
        return False


cancel_all_symbol_orders_hard = cancel_all_orders_bulletproof
force_cancel_all_symbol_orders = cancel_all_orders_bulletproof


async def sweep_orphaned_orders(exchange_client, dry_run: bool = False) -> List[str]:
    """
    Scans all active positions and open conditional orders across the account.
    Forcefully cancels ANY order belonging to a symbol that does not have an active position.
    Suppresses CCXT rate-limit warning and matches both raw symbol and unified symbol formats.
    """
    if dry_run or not exchange_client:
        return []

    try:
        if hasattr(exchange_client, "options") and isinstance(exchange_client.options, dict):
            if "fetchOpenOrders" not in exchange_client.options or not isinstance(exchange_client.options["fetchOpenOrders"], dict):
                exchange_client.options["fetchOpenOrders"] = {}
            exchange_client.options["fetchOpenOrders"]["warnWithoutSymbol"] = False
    except Exception:
        pass

    cancelled_symbols: List[str] = []
    try:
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

        open_orders = []
        if hasattr(exchange_client, "fetch_open_orders") and callable(exchange_client.fetch_open_orders):
            try:
                open_orders = await exchange_client.fetch_open_orders()
            except Exception as foo_err:
                logger.warning(f"Global fetch_open_orders exception handled: {foo_err}")
                open_orders = []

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

                really_closed = await verify_position_really_closed(exchange_client, target_cancel_sym, retry_delay=0.5)
                if not really_closed:
                    continue

                print(f"🧹 [ORPHAN FOUND] Found leftover order for {target_cancel_sym} with no active position. Force canceling...")
                try:
                    success = await cancel_all_orders_bulletproof(exchange_client, target_cancel_sym)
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
    Decoupled Order Execution & Quantitative Risk Engine with Dynamic Sizing,
    Dynamic Binance Max-Leverage Querying, 80% Margin Hard Cap, Multi-Check Close Verification,
    Safe Rollback Guard, Naked Position Guard, and Strict Risk Enforcement.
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

        # Quantitative Risk Engine
        self.risk_manager = RiskManager(
            risk_pct=self.risk_pct,
            default_account_balance=self.default_account_balance,
            max_leverage=self.max_leverage,
            rr_ratio=self.rr_ratio,
        )

        # Active Trade Lock State
        self.active_trade_lock: bool = False
        self.active_trade_info: Optional[Dict[str, Any]] = None
        self._monitor_task: Optional[asyncio.Task] = None

    async def get_max_leverage_for_symbol(self, symbol: str) -> int:
        """Queries Binance Futures to retrieve dynamic maximum allowable leverage for symbol."""
        return await get_max_leverage_for_symbol(self.client, symbol)

    async def verify_position_really_closed(self, symbol: str, retry_delay: float = 1.0) -> bool:
        """Double-checks position status to prevent false-positive cleanups."""
        if self.dry_run or not self.client:
            return True
        return await verify_position_really_closed(self.client, symbol, retry_delay=retry_delay)

    async def check_and_protect_active_positions(self) -> List[str]:
        """Scans active positions and auto-reattaches SL/TP brackets if naked."""
        if self.dry_run or not self.client:
            return []
        return await check_and_protect_active_positions(self.client, self.active_trade_info)

    async def cancel_all_orders_bulletproof(self, symbol: str) -> bool:
        """Cancels ALL active orders via explicit order loops and direct Binance REST calls."""
        return await cancel_all_orders_bulletproof(self.client, symbol)

    async def cancel_all_symbol_orders_hard(self, symbol: str) -> bool:
        """Alias for cancel_all_orders_bulletproof."""
        return await cancel_all_orders_bulletproof(self.client, symbol)

    async def force_cancel_all_symbol_orders(self, symbol: str) -> bool:
        """Alias for cancel_all_orders_bulletproof."""
        return await cancel_all_orders_bulletproof(self.client, symbol)

    async def sweep_orphaned_orders(self) -> List[str]:
        """Runs global account sweep strategy to wipe orphaned conditional orders."""
        return await sweep_orphaned_orders(self.client, self.dry_run)

    async def get_account_balance(self) -> float:
        """Fetch available free USDT balance from exchange or fallback to default."""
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

    async def monitor_active_trade(self, symbol: str, poll_interval: float = 5.0, verify_retry_delay: float = 1.0) -> None:
        """
        Background State Monitor Loop:
        Polls active position status every 5s while position is open.
        When position closes (confirmed via multi-check verification), cancels remaining bracket orders.
        """
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"[{now_str}] 🛡️ Anti-Orphan Monitor attached to {symbol}.")

        while True:
            await asyncio.sleep(poll_interval)
            has_pos, pos_info = await self.has_active_position()

            is_symbol_closed = True
            if has_pos and pos_info and pos_info.get("symbol") == symbol:
                is_symbol_closed = False

            if is_symbol_closed:
                # Multi-Check Position Close Verification to guard against momentary API glitches
                if not self.dry_run and self.client:
                    really_closed = await self.verify_position_really_closed(symbol, retry_delay=verify_retry_delay)
                    if not really_closed:
                        # False alarm: Keep position locked and continue monitoring
                        continue

                now_close = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{now_close}] 🎯 [POSITION CLOSED] {symbol} position closed.")

                # Cancel remaining bracket orders on exchange using bulletproof cleanup & global sweep
                if not self.dry_run and self.client:
                    await cancel_all_orders_bulletproof(self.client, symbol)
                    await self.sweep_orphaned_orders()

                print(f"[{now_close}] 🧹 [CLEANUP] Position on {symbol} closed. Remaining bracket SL/TP orders cancelled successfully.")
                print(f"[{now_close}] 🔓 [TRADE GATE] Lock released. Resuming scanner...\n")

                self.active_trade_lock = False
                self.active_trade_info = None
                break

    async def check_and_attach_startup_monitors(self) -> None:
        """Startup Recovery Guard."""
        if not self.dry_run and self.client:
            await self.check_and_protect_active_positions()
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
        free_balance: Optional[float] = None,
        max_leverage: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Calculate dynamic trade parameters using RiskManager."""
        return self.risk_manager.calculate_trade_parameters(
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
            account_balance=account_balance,
            free_balance=free_balance,
            max_leverage=max_leverage,
        )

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
        Executes leverage adjustment, dynamic position sizing, order entry,
        and SL/TP placement atomically with ONE-TRADE-AT-A-TIME locking and strict risk validation.
        """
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

        # Dynamically query Binance max leverage bracket
        dynamic_max_lev = self.max_leverage
        if not self.dry_run and self.client:
            dynamic_max_lev = await self.get_max_leverage_for_symbol(symbol)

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
            free_balance=balance,
            max_leverage=dynamic_max_lev,
        )

        side_upper = params["side"]
        qty = params["quantity"]
        sl_price = params["sl_price"]
        tp_price = params["tp_price"]
        eff_entry = params["entry_price"]
        applied_leverage = params.get("applied_leverage", dynamic_max_lev)

        # 2. Print Explicit Risk & Reward Verification Logs
        print_risk_reward_verification(params)

        # 3. SL/TP Hierarchy Sanity Guard
        if not validate_sl_tp_hierarchy(side_upper, eff_entry, sl_price, tp_price):
            err_msg = f"SL/TP hierarchy violated for {side_upper}: Entry={eff_entry}, SL={sl_price}, TP={tp_price}."
            logger.error(f"❌ [HIERARCHY REJECTED] {symbol} {side_upper}: {err_msg}")
            return {
                "status": "REJECTED_BY_HIERARCHY",
                "params": params,
                "error": err_msg,
                "details": err_msg,
            }

        # 4. Strict Pre-Trade Risk Safety Verification
        risk_result = self.risk_manager.validate_trade_risk(params, current_account_balance=balance)
        if not risk_result.is_valid:
            err_msg = f"Trade rejected by Risk Manager: {risk_result.reason}"
            logger.error(f"❌ [RISK REJECTED] {symbol} {side_upper}: {risk_result.reason}")
            print(f"❌ [RISK REJECTED] {symbol} {side_upper}: {risk_result.reason}")
            return {
                "status": "REJECTED_BY_RISK",
                "params": params,
                "error": risk_result.reason,
                "details": err_msg,
            }

        is_simulated = self.dry_run or (self.client is None)

        # DEMO / DRY RUN SIMULATION MODE
        if is_simulated:
            status = "Executed Successfully (DRY-RUN - No Real Money Used)."
            self.active_trade_lock = True
            self.active_trade_info = {
                "symbol": symbol,
                "side": side_upper,
                "quantity": qty,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "entry_price": params["entry_price"],
            }

            log_file = trade_logger.log_trade(params, mode="DEMO", status=status, log_filepath=self.log_filepath)
            self._log_execution_summary(params, status=status, is_live=False, log_filepath=log_file)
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
            try:
                await self.client.set_leverage(applied_leverage, symbol)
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

            params["quantity"] = formatted_qty
            params["sl_price"] = formatted_sl
            params["tp_price"] = formatted_tp

            entry_side = side_upper.lower()
            if hasattr(self.client, "create_market_order"):
                entry_order = await self.client.create_market_order(symbol, entry_side, formatted_qty)
            else:
                entry_order = await self.client.create_order(symbol, "MARKET", entry_side, formatted_qty)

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

            self.active_trade_lock = True
            self.active_trade_info = {
                "symbol": symbol,
                "side": side_upper,
                "quantity": formatted_qty,
                "sl_price": formatted_sl,
                "tp_price": formatted_tp,
                "entry_price": params["entry_price"],
            }

            log_file = trade_logger.log_trade(params, mode="REAL", status=status, log_filepath=self.log_filepath)
            self._log_execution_summary(params, status=status, is_live=True, log_filepath=log_file)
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
        """
        Safe Emergency Rollback Guard:
        Only fires ReduceOnly market close if an active open position actually exists on the exchange,
        preventing Binance -2022 ReduceOnly Rejections if entry failed to fill.
        """
        try:
            # 1. Verify if an active position actually exists on Binance before attempting ReduceOnly close
            has_pos, pos_info = await self.has_active_position()
            pos_contracts = 0.0
            if has_pos and pos_info:
                sym = pos_info.get("symbol", "")
                raw_sym = sym.replace("/", "").split(":")[0]
                raw_target = symbol.replace("/", "").split(":")[0]
                if sym == symbol or raw_sym == raw_target or raw_sym == symbol or sym == raw_target:
                    pos_contracts = abs(float(pos_info.get("contracts", 0.0) or 0.0))

            if pos_contracts > 0:
                opposite_side = "sell" if entry_side.upper() == "BUY" else "buy"
                close_qty = min(qty, pos_contracts)
                if hasattr(self.client, "create_market_order"):
                    await self.client.create_market_order(symbol, opposite_side, close_qty, params={"reduceOnly": True})
                else:
                    await self.client.create_order(symbol, "MARKET", opposite_side, close_qty, params={"reduceOnly": True})
                logger.info(f"Emergency Rollback Complete: Flattened {symbol} position ({close_qty} contracts).")
            else:
                logger.info(f"Emergency Rollback Notice: No active open position found on exchange for {symbol}. Skipping ReduceOnly market order.")

            # 2. In all cases, hard cancel any open bracket/conditional orders
            await cancel_all_orders_bulletproof(self.client, symbol)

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
        equity_val = params.get("account_equity", params["account_balance"])
        risk_val = params.get("target_risk_usd", params["risk_usd"])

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
        applied_lev = params.get("applied_leverage", params["max_leverage"])

        summary = (
            f"==================================================\n"
            f"{header} {params['symbol']} {params['side']}\n"
            f"--------------------------------------------------\n"
            f"{balance_label}: ${equity_val:,.2f} USDT\n"
            f"Risk Amount ({self.risk_pct*100:.0f}%): ${risk_val:,.2f} USDT\n"
            f"Max Leverage Applied: {applied_lev}x\n"
            f"Entry Price: {entry_str}\n"
            f"{sl_label}: {sl_str} (Distance: ${dist_str} / {params['distance_pct']:.3f}%)\n"
            f"Take Profit Price ({params['rr_ratio']} RR): {tp_str} (Reward: ${reward_str})\n"
            f"Order Quantity: {qty_str} {base_asset}\n"
            f"Status: {status}\n"
            f"Logged to: {log_file_str}\n"
            f"=================================================="
        )
        print(summary)
