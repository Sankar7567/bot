"""
Two-Tiered Asynchronous Pipeline Architecture (30m Macro + 3m Micro Stack) (main.py)

Supports:
1. Zero-Risk Local Paper Trading Mode on Live Binance Futures Market Data (Default)
2. 30m Macro Trend Direction (ADX >= 25.0, EMA9/EMA21 Stack)
3. 3m Micro Heikin-Ashi Transition Trigger Verification
4. Dynamic 1.5x ATR Volatility Stop Loss & Strict 1:3 Risk-to-Reward Ratio
5. Real-Time In-Memory Paper Engine with Virtual Wallet Sizing & Taker Fee Accounting
"""

import argparse
import asyncio
import datetime
import logging
import os
import signal
import sys
from typing import List, Dict, Tuple, Optional

# Enforce UTF-8 encoding across Windows consoles, piped processes, and pythonw
if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
elif sys.stdout is None:
    try:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    except Exception:
        pass

if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
elif sys.stderr is None:
    try:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    level=logging.ERROR,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)] if sys.stdout else None,
)
for logger_name in [
    "websockets", "asyncio", "urllib3", "aiohttp", "root",
    "stream_manager", "ha_engine", "strategy_signal", "regime_filter", "ranker", "order_execution", "paper_engine"
]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

logger = logging.getLogger(__name__)

import config
from models import StandardCandle, HACandle, Signal
from stream_manager import BinanceFuturesStreamManager, STABLECOIN_BLACKLIST
from ha_engine import MultiSymbolHAEngine, HACalculator
from strategy_signal import StrategySignalDetector, verify_3m_new_trigger, calculate_atr
from regime_filter import RegimeFilter
from ranker import RankerEngine, SignalCandidate
from order_execution import OrderExecutionEngine, init_exchange
from paper_engine import LocalPaperEngine

# Shared Thread-Safe Watchlist Memory mapping symbol -> (signal_type, composite_score)
ActiveWatchlist: Dict[str, Tuple[str, float]] = {}


class TwoTieredTradingPipeline:
    """
    Two-Tiered Scanner Pipeline:
    - Tier 1: 30m Macro Scan over 500+ pairs (ADX >= 25 & EMA9/EMA21 Cross).
    - Tier 2: 3m Micro Live NEW Entry Trigger Monitoring with 1.5x ATR & 1:3 RR.
    """

    def __init__(
        self,
        symbols: Optional[List[str]] = None,
        interval: Optional[str] = None,
        interval_macro: str = config.INTERVAL_MACRO,
        interval_micro: str = config.INTERVAL_MICRO,
        wick_tolerance: float = 0.01,
        adx_threshold: float = config.ADX_MIN,
        concurrency_limit: int = 50,
        top_n: int = 10,
        dry_run: Optional[bool] = None,
        paper_trading: bool = config.PAPER_TRADING,
        risk_pct: float = config.RISK_PERCENT,
        max_leverage: int = config.MAX_LEVERAGE,
        exchange_client=None,
        state_filepath: Optional[str] = None,
        db_filepath: Optional[str] = None,
        enable_persistence: bool = True,
    ):
        self.symbols = [s for s in symbols if s not in STABLECOIN_BLACKLIST] if symbols else None
        self.interval_macro = interval if interval else interval_macro
        self.interval_micro = interval_micro
        self.concurrency_limit = concurrency_limit
        self.top_n = top_n
        self.paper_trading = paper_trading

        self.stream_manager = BinanceFuturesStreamManager(
            symbols=self.symbols,
            interval=self.interval_macro,
            buffer_size=100,
        )
        self.ha_engine_macro = MultiSymbolHAEngine(max_history_per_symbol=100)
        self.ha_engine_micro = MultiSymbolHAEngine(max_history_per_symbol=50)
        self.regime_filter = RegimeFilter(adx_threshold=adx_threshold)
        self.signal_detector = StrategySignalDetector(wick_tolerance=wick_tolerance)
        self.ranker = RankerEngine()

        # Real Live Order Execution Engine
        self.order_engine = OrderExecutionEngine(
            exchange_client=exchange_client,
            dry_run=dry_run,
            risk_pct=risk_pct,
            default_account_balance=config.DEFAULT_BALANCE,
            max_leverage=max_leverage,
            rr_ratio=config.RR_RATIO,
        )

        # Local Zero-Risk Paper Trading Engine with State Persistence
        self.paper_engine = LocalPaperEngine(
            initial_balance_usdt=config.VIRTUAL_INITIAL_BALANCE,
            log_filepath=getattr(config, "TRADES_LOG_FILE", "trades_log.csv"),
            state_filepath=state_filepath,
            db_filepath=db_filepath,
            enable_persistence=enable_persistence,
        )

    @property
    def ha_engine(self) -> MultiSymbolHAEngine:
        """Property alias for ha_engine_macro."""
        return self.ha_engine_macro

    async def run_pipeline(self) -> List[SignalCandidate]:
        """Alias for execute_macro_scan."""
        return await self.execute_macro_scan()

    async def execute_macro_scan(self) -> List[SignalCandidate]:
        """
        Run 30m Macro Scan across Futures pairs and update ActiveWatchlist.
        """
        history_map = await self.stream_manager.scan_all_symbols_rest(
            symbols=self.symbols,
            interval=self.interval_macro,
            limit=100,
            concurrency_limit=self.concurrency_limit,
        )

        candidates: List[SignalCandidate] = []

        for symbol, candles in history_map.items():
            if symbol in STABLECOIN_BLACKLIST or len(candles) < 25:
                continue

            regime, stats = self.regime_filter.get_regime(candles)
            if regime == "SIDEWAYS":
                continue

            self.ha_engine_macro.seed_symbol_history(symbol, candles)
            calc = self.ha_engine_macro.get_calculator(symbol)
            ha_candles = calc.ha_buffer

            if len(ha_candles) < 3:
                continue

            sig = self.signal_detector.detect_signal(candles, ha_candles, regime=regime)
            if sig.signal_type not in ("BUY", "SELL"):
                continue

            c3_std = candles[-1]
            c1_ha = ha_candles[-3]
            c2_ha = ha_candles[-2]
            c3_ha = ha_candles[-1]

            vol_20 = [c.volume for c in candles[-20:]]
            sma_vol_20 = sum(vol_20) / float(len(vol_20))
            rvol = c3_std.volume / max(sma_vol_20, 1e-8)

            adx_val = stats.get("adx", 0.0)
            atr_val = stats.get("atr", 1e-8)
            c3_body = abs(c3_ha.close - c3_ha.open)
            body_to_atr_ratio = c3_body / max(atr_val, 1e-8)

            composite_score = RankerEngine.calculate_composite_score(rvol, adx_val, body_to_atr_ratio)

            candidate = SignalCandidate(
                symbol=symbol,
                signal_type=sig.signal_type,
                rvol=round(rvol, 2),
                adx=adx_val,
                body_to_atr_ratio=round(body_to_atr_ratio, 2),
                composite_score=composite_score,
                candle_1=c1_ha,
                candle_2=c2_ha,
                candle_3=c3_ha,
                timestamp=c3_ha.timestamp,
                reason=sig.reason,
            )
            candidates.append(candidate)

        top_setups = self.ranker.rank_candidates(candidates, top_n=self.top_n)

        # Update global ActiveWatchlist memory
        ActiveWatchlist.clear()
        for cand in top_setups:
            ActiveWatchlist[cand.symbol] = (cand.signal_type, cand.composite_score)

        return top_setups

    async def execute_micro_scan(self) -> List[Tuple[str, str, HACandle]]:
        """
        Poll 3m candles for symbols in ActiveWatchlist, verify NEW 3m HA transition,
        calculate dynamic 1.5x ATR Stop Loss & 1:3 RR, and trigger Paper or Live order execution.
        """
        # 1. PAPER TRADING LIFECYCLE EVALUATION
        if self.paper_trading:
            has_paper_pos, paper_pos = self.paper_engine.has_active_position()
            if has_paper_pos and paper_pos:
                active_sym = paper_pos["symbol"]
                # Fetch latest 3m candle to check SL/TP triggers
                recent_kline = await self.stream_manager.scan_all_symbols_rest(
                    symbols=[active_sym],
                    interval=self.interval_micro,
                    limit=2,
                    concurrency_limit=1,
                )
                if recent_kline and active_sym in recent_kline and len(recent_kline[active_sym]) > 0:
                    latest_bar = recent_kline[active_sym][-1]
                    closed_record = self.paper_engine.check_active_position(
                        current_high=latest_bar.high,
                        current_low=latest_bar.low,
                        current_close=latest_bar.close,
                        symbol=active_sym,
                    )
                    if not closed_record:
                        # Position still active
                        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        side = paper_pos["side"]
                        entry = paper_pos["entry_price"]
                        cur_close = latest_bar.close
                        floating_pnl = ((cur_close - entry) if side == "BUY" else (entry - cur_close)) * paper_pos["qty"]
                        print(f"[{now_str}] 📄 [PAPER ACTIVE] {active_sym} {side} @ ${entry:.5f} | Current: ${cur_close:.5f} | PnL: ${floating_pnl:+.4f} USDT")
                        return []
                return []

        # 2. LIVE TRADING GATE CHECK
        else:
            has_pos, pos_info = await self.order_engine.has_active_position()
            if has_pos:
                active_sym = pos_info.get("symbol") if pos_info else "UNKNOWN"
                now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{now_str}] ⏸️ [TRADE GATE] Active position in {active_sym}. Skipping 3m triggers...")
                return []

        if not ActiveWatchlist:
            return []

        active_symbols = list(ActiveWatchlist.keys())
        micro_history = await self.stream_manager.scan_all_symbols_rest(
            symbols=active_symbols,
            interval=self.interval_micro,
            limit=25,  # Fetch 25 bars to ensure robust ATR(14) calculation
            concurrency_limit=self.concurrency_limit,
        )

        triggers: List[Tuple[str, str, HACandle]] = []
        triggered_symbols: List[str] = []

        for symbol in active_symbols:
            direction_tuple = ActiveWatchlist.get(symbol)
            if not direction_tuple:
                continue

            direction, score = direction_tuple
            candles = micro_history.get(symbol, [])

            if len(candles) < 15:
                continue

            ha_list = self.ha_engine_micro.seed_symbol_history(symbol, candles)
            if len(ha_list) < 3:
                continue

            c1_3m = ha_list[-3]  # 2 bars ago
            c2_3m = ha_list[-2]  # 1 bar ago
            c3_3m = ha_list[-1]  # Latest closed 3m candle trigger

            # Verify NEW 3m Heikin-Ashi transition entry
            is_new_trigger = verify_3m_new_trigger(c2_3m, c3_3m, direction=direction)
            if is_new_trigger:
                triggers.append((symbol, direction, c3_3m))
                triggered_symbols.append(symbol)

                # Compute Dynamic ATR(14) on 3m timeframe
                atr_val = calculate_atr(candles, period=config.ATR_PERIOD)
                entry_price = float(c3_3m.close)

                # Dynamic 1.5x ATR Stop Loss & 1:3 RR Take Profit
                sl_price, tp_price, sl_dist, tp_dist = self.order_engine.risk_manager.calculate_atr_sl_and_tp(
                    side=direction,
                    entry_price=entry_price,
                    atr=atr_val,
                    atr_multiplier=config.ATR_MULTIPLIER,
                    rr_ratio=config.RR_RATIO,
                )

                # PAPER TRADING EXECUTION
                if self.paper_trading:
                    virtual_bal = self.paper_engine.virtual_balance
                    target_risk = virtual_bal * config.RISK_PERCENT  # 5% virtual risk
                    qty = target_risk / max(sl_dist, 1e-8)
                    notional = qty * entry_price
                    applied_leverage = min(config.MAX_LEVERAGE, max(1, int(notional / max(virtual_bal, 1e-8)) + 1))

                    self.paper_engine.open_position(
                        symbol=symbol,
                        side=direction,
                        qty=qty,
                        entry_price=entry_price,
                        sl_price=sl_price,
                        tp_price=tp_price,
                        applied_leverage=applied_leverage,
                        atr=atr_val,
                    )
                    break

                # LIVE REAL-MONEY EXECUTION
                else:
                    trade_res = await self.order_engine.execute_trade(
                        symbol=symbol,
                        side=direction,
                        candle_1=c1_3m,
                        candle_2=c2_3m,
                        candle_3=c3_3m,
                    )
                    if trade_res.get("status") in ("SUCCESS", "DRY_RUN"):
                        break

        for sym in triggered_symbols:
            ActiveWatchlist.pop(sym, None)

        return triggers


# Backward compatibility alias
TopSetupScannerPipeline = TwoTieredTradingPipeline


async def macro_30m_loop(pipeline: TwoTieredTradingPipeline, sleep_seconds: int = 1800, run_once: bool = False) -> None:
    """30m Macro Tier Loop running every 30 minutes."""
    while True:
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print("==========================================")
        print(f"[{now_str}] 🌐 30M MACRO SCAN COMPLETE (ADX >= {config.ADX_MIN} & EMA9/21)")
        print("==========================================")

        try:
            top_setups = await pipeline.execute_macro_scan()
            if top_setups:
                for cand in top_setups:
                    print(f"  • {cand.symbol} {cand.signal_type} (Score: {cand.composite_score})")
            else:
                print("  • No 30m macro candidates matched regime & 3-candle setup.")

            print(f"✅ Active Watchlist updated with {len(ActiveWatchlist)} pairs.\n")
        except Exception as e:
            print(f"Error in 30m macro loop: {e}", file=sys.stderr)

        if run_once:
            break

        await asyncio.sleep(sleep_seconds)


# Alias for backward compatibility
macro_15m_loop = macro_30m_loop


async def micro_3m_loop(pipeline: TwoTieredTradingPipeline, sleep_seconds: int = 180, run_once: bool = False) -> None:
    """3m Micro Tier Loop monitoring active watchlist every 3 minutes."""
    while True:
        if not run_once:
            await asyncio.sleep(sleep_seconds)

        if not pipeline.paper_trading:
            # Naked Position Guard for live trading
            try:
                await pipeline.order_engine.check_and_protect_active_positions()
            except Exception as protect_err:
                logger.warning(f"Naked position protection check error: {protect_err}")

        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        mode_label = "📄 [PAPER MODE]" if pipeline.paper_trading else "🔴 [LIVE MODE]"
        print(f"[{now_str}] {mode_label} 🔍 Monitoring {len(ActiveWatchlist)} Active Pairs on 3m...")

        try:
            triggers = await pipeline.execute_micro_scan()
            for sym, direction, ha_candle in triggers:
                print(f"🔥 [3M TRIGGER CONFIRMED] {sym} {direction} | Strong 3m HA Transition!")
        except Exception as e:
            print(f"Error in 3m micro loop: {e}", file=sys.stderr)

        if run_once:
            break


# Alias for backward compatibility
micro_1m_loop = micro_3m_loop


async def heartbeat_10m_loop(
    pipeline: TwoTieredTradingPipeline,
    sleep_seconds: int = config.HEARTBEAT_INTERVAL_SECONDS,
    run_once: bool = False,
) -> None:
    """
    Periodic 10-Minute Balance Heartbeat Routine:
    Logs wallet balance, cumulative realized PnL, and current open position status.
    Format: [YYYY-MM-DD HH:MM:SS] 💰 [WALLET UPDATE] Current Balance: $X.XX USDT | Realized PnL: $X.XX | Open Position: [SYMBOL or None]
    """
    while True:
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            if pipeline.paper_trading:
                balance = pipeline.paper_engine.virtual_balance
                summary = pipeline.paper_engine.get_performance_summary()
                realized_pnl = summary.get("total_net_pnl", 0.0)
                has_pos, pos = pipeline.paper_engine.has_active_position()
                pos_str = pos.get("symbol", "None") if (has_pos and pos) else "None"
            else:
                try:
                    balance = await pipeline.order_engine.get_account_balance()
                except Exception:
                    balance = config.DEFAULT_BALANCE
                has_pos, pos_info = await pipeline.order_engine.has_active_position()
                pos_str = pos_info.get("symbol", "None") if (has_pos and pos_info) else "None"
                realized_pnl = 0.0

            pnl_str = f"${realized_pnl:+.2f}".replace("$-", "-$").replace("$+", "+$") if realized_pnl != 0 else "$0.00"
            print(
                f"[{now_str}] 💰 [WALLET UPDATE] Current Balance: ${balance:.2f} USDT | "
                f"Realized PnL: {pnl_str} | Open Position: {pos_str}"
            )
        except Exception as e:
            print(f"Error in 10m heartbeat loop: {e}", file=sys.stderr)

        if run_once:
            break

        await asyncio.sleep(sleep_seconds)


async def async_main():
    parser = argparse.ArgumentParser(description="Two-Tiered Scanner Pipeline (30m Macro + 3m Micro Stack with Zero-Risk Paper Engine)")
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated list of symbols (e.g. BTCUSDT,ETHUSDT,DOGEUSDT)")
    parser.add_argument("--top", type=int, default=10, help="Number of top candidates to output (default: 10)")
    parser.add_argument("--adx-min", type=float, default=config.ADX_MIN, help="Minimum ADX threshold (default: 25.0)")
    parser.add_argument("--concurrency", type=int, default=50, help="Parallel HTTP request limit (default: 50)")
    parser.add_argument("--wick-tolerance", type=float, default=0.01, help="Max wick ratio relative to body (default: 0.01 = 1%%)")
    parser.add_argument("--live", action="store_true", help="Enable REAL-MONEY live order placement (Default is Paper Trading)")
    parser.add_argument("--once", action="store_true", help="Run a single 30m macro scan + 3m micro scan pass and exit")
    parser.add_argument("--reset-state", action="store_true", help="Reset persistent demo paper trading balance and trade history")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
        for name in ["stream_manager", "ha_engine", "strategy_signal", "regime_filter", "ranker", "order_execution", "paper_engine"]:
            logging.getLogger(name).setLevel(logging.INFO)

    target_symbols = None
    if args.symbols:
        target_symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    is_live_mode = args.live
    is_paper_mode = not is_live_mode

    exchange_client = None
    if is_live_mode:
        exchange_client = await init_exchange()

    pipeline = TwoTieredTradingPipeline(
        symbols=target_symbols,
        interval_macro=config.INTERVAL_MACRO,
        interval_micro=config.INTERVAL_MICRO,
        wick_tolerance=args.wick_tolerance,
        adx_threshold=args.adx_min,
        concurrency_limit=args.concurrency,
        top_n=args.top,
        dry_run=not is_live_mode,
        paper_trading=is_paper_mode,
        exchange_client=exchange_client,
    )

    if args.reset_state and is_paper_mode:
        pipeline.paper_engine.reset_state()
        print("🔄 [STATE RESET] Persistent trading state has been reset to starting balance.")

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n==================================================")
    if is_paper_mode:
        print(f"📄 [STARTING ZERO-RISK LOCAL PAPER TRADING]")
        print(f"Timeframe Stack: 30m Macro Trend / 3m Micro Execution")
        print(f"Virtual Starting Balance: ${pipeline.paper_engine.virtual_balance:.2f} USDT")
        print(f"Risk Per Trade: 5% | Volatility Stop: 1.5x ATR(14) | Reward: 1:3 RR")
        print(f"Live Public Binance Market Feeds: ENABLED")
    else:
        print(f"🔴 [STARTING LIVE TRADING ON BINANCE FUTURES]")
        print(f"Real API Orders: ACTIVE")
    print(f"==================================================\n")

    # Setup signal handlers for graceful shutdown
    loop = asyncio.get_running_loop()
    main_tasks: List[asyncio.Task] = []

    def _handle_shutdown(sig_name: str) -> None:
        print(f"\n🛑 [SYSTEMD] Shutdown signal ({sig_name}) received.")
        if is_paper_mode:
            summary = pipeline.paper_engine.get_performance_summary()
            print(f"📄 [PAPER SUMMARY] Trades: {summary['total_trades']} | Win Rate: {summary['win_rate']}% | PnL: ${summary['total_net_pnl']:+.4f} USDT | ROI: {summary['roi_pct']:+.2f}%")
        for t in main_tasks:
            if not t.done():
                t.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _handle_shutdown, sig.name)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        if not is_paper_mode:
            await pipeline.order_engine.check_and_protect_active_positions()
            await pipeline.order_engine.sweep_orphaned_orders()
            await pipeline.order_engine.check_and_attach_startup_monitors()

        if args.once:
            await macro_30m_loop(pipeline, sleep_seconds=0, run_once=True)
            await micro_3m_loop(pipeline, sleep_seconds=0, run_once=True)
            await heartbeat_10m_loop(pipeline, sleep_seconds=0, run_once=True)
            if is_paper_mode:
                summary = pipeline.paper_engine.get_performance_summary()
                print(f"\n📄 [SESSION STATS] Virtual Balance: ${summary['virtual_balance']:.2f} USDT | Total Trades: {summary['total_trades']}")
        else:
            task_macro = asyncio.create_task(macro_30m_loop(pipeline, sleep_seconds=1800))
            task_micro = asyncio.create_task(micro_3m_loop(pipeline, sleep_seconds=180))
            task_heartbeat = asyncio.create_task(heartbeat_10m_loop(pipeline, sleep_seconds=config.HEARTBEAT_INTERVAL_SECONDS))
            main_tasks.extend([task_macro, task_micro, task_heartbeat])
            await asyncio.gather(task_macro, task_micro, task_heartbeat)

    except asyncio.CancelledError:
        print("🛑 Main pipeline loop stopped cleanly.")
    finally:
        if exchange_client and hasattr(exchange_client, "close") and callable(exchange_client.close):
            try:
                res = exchange_client.close()
                if asyncio.iscoroutine(res):
                    await res
                print("🛑 Exchange client connection closed successfully.")
            except Exception as close_err:
                logger.error(f"Error closing exchange client: {close_err}")


def main() -> None:
    try:
        asyncio.run(async_main())
    except (KeyboardInterrupt, SystemExit):
        print("\nPipeline shutdown by user.")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
