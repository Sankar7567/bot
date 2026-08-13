"""
Two-Tiered Asynchronous Pipeline Architecture with 1m Live Micro-Scanning & Lifetime Risk Engine (main.py)

Architecture:
1. Macro Loop (Every 15m):
   - Scans 500+ Binance USDT Futures pairs.
   - Runs Regime Filter -> Strategy Signal (3-Candle HA) -> Ranker Engine.
   - Outputs Top 10 setups and updates shared `ActiveWatchlist`.
2. Micro Loop (Every 1m):
   - Checks Trade Gate (`has_active_position()`). If an active position exists, skips entry evaluation.
   - Polls ONLY symbols inside `ActiveWatchlist`.
   - Verifies 1m NEW Strong HA Entry (`candle_1` non-strong -> `candle_2` strong zero-wick).
   - Executes Order Execution Engine (`order_execution.py`) with 5% equity risk & 1:5 RR SL/TP bracket.
   - Activates Active Trade Lock and attaches background Anti-Orphan Order Cleanup monitor.
"""

import argparse
import asyncio
import datetime
import logging
import signal
import sys
from typing import List, Dict, Tuple, Optional

import logging
logging.basicConfig(level=logging.ERROR)
for logger_name in [
    "websockets", "asyncio", "urllib3", "aiohttp", "root",
    "stream_manager", "ha_engine", "strategy_signal", "regime_filter", "ranker", "order_execution"
]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

import config
from models import StandardCandle, HACandle, Signal
from stream_manager import BinanceFuturesStreamManager, STABLECOIN_BLACKLIST
from ha_engine import MultiSymbolHAEngine, HACalculator
from strategy_signal import StrategySignalDetector, verify_1m_new_trigger
from regime_filter import RegimeFilter
from ranker import RankerEngine, SignalCandidate
from order_execution import OrderExecutionEngine, init_exchange

# Shared Thread-Safe Watchlist Memory mapping symbol -> (signal_type, composite_score)
ActiveWatchlist: Dict[str, Tuple[str, float]] = {}


class TwoTieredTradingPipeline:
    """
    Two-Tiered Scanner Pipeline:
    - Tier 1: 15m Macro Scan over 500+ pairs.
    - Tier 2: 1m Micro Live NEW Entry Trigger Monitoring over active watchlist.
    """

    def __init__(
        self,
        symbols: Optional[List[str]] = None,
        interval: Optional[str] = None,
        interval_macro: str = "15m",
        interval_micro: str = "1m",
        wick_tolerance: float = 0.01,
        adx_threshold: float = 25.0,
        concurrency_limit: int = 50,
        top_n: int = 10,
        dry_run: Optional[bool] = None,
        risk_pct: float = config.RISK_PERCENT,
        max_leverage: int = config.MAX_LEVERAGE,
        exchange_client=None,
    ):
        self.symbols = [s for s in symbols if s not in STABLECOIN_BLACKLIST] if symbols else None
        self.interval_macro = interval if interval else interval_macro
        self.interval_micro = interval_micro
        self.concurrency_limit = concurrency_limit
        self.top_n = top_n

        self.stream_manager = BinanceFuturesStreamManager(
            symbols=self.symbols,
            interval=self.interval_macro,
            buffer_size=100,
        )
        self.ha_engine_macro = MultiSymbolHAEngine(max_history_per_symbol=100)
        self.ha_engine_micro = MultiSymbolHAEngine(max_history_per_symbol=20)
        self.regime_filter = RegimeFilter(adx_threshold=adx_threshold)
        self.signal_detector = StrategySignalDetector(wick_tolerance=wick_tolerance)
        self.ranker = RankerEngine()

        self.order_engine = OrderExecutionEngine(
            exchange_client=exchange_client,
            dry_run=dry_run,
            risk_pct=risk_pct,
            default_account_balance=config.DEFAULT_BALANCE,
            max_leverage=max_leverage,
            rr_ratio=config.RR_RATIO,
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
        Run 15m Macro Scan across all ~500 Futures pairs and update ActiveWatchlist.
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
        Poll 1m candles for symbols in ActiveWatchlist ONLY, verify NEW 1m HA transition,
        and trigger order execution & risk engine.
        Enforces Trade Gate locking (One Trade at a Time).
        """
        # 1. Trade Gate Check: If an active position exists, skip execution
        has_pos, pos_info = await self.order_engine.has_active_position()
        if has_pos:
            active_sym = pos_info.get("symbol") if pos_info else "UNKNOWN"
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now_str}] ⏸️ [TRADE GATE] Active position in {active_sym}. Skipping 1m triggers...")
            return []

        if not ActiveWatchlist:
            return []

        active_symbols = list(ActiveWatchlist.keys())
        micro_history = await self.stream_manager.scan_all_symbols_rest(
            symbols=active_symbols,
            interval=self.interval_micro,
            limit=10,
            concurrency_limit=self.concurrency_limit,
        )

        triggers: List[Tuple[str, str, HACandle]] = []
        triggered_symbols: List[str] = []

        for symbol in active_symbols:
            # Re-check trade gate before taking another entry in the same loop
            has_pos_inner, _ = await self.order_engine.has_active_position()
            if has_pos_inner:
                break

            direction_tuple = ActiveWatchlist.get(symbol)
            if not direction_tuple:
                continue

            direction, score = direction_tuple
            candles = micro_history.get(symbol, [])

            if len(candles) < 3:
                continue

            ha_list = self.ha_engine_micro.seed_symbol_history(symbol, candles)
            if len(ha_list) < 3:
                continue

            c1_1m = ha_list[-3]  # Candle 1 (2 mins ago)
            c2_1m = ha_list[-2]  # Candle 2 (1 min ago)
            c3_1m = ha_list[-1]  # Candle 3 (Latest closed 1m candle trigger)

            # Verify NEW 1m Heikin-Ashi transition entry
            is_new_trigger = verify_1m_new_trigger(c2_1m, c3_1m, direction=direction)
            if is_new_trigger:
                triggers.append((symbol, direction, c3_1m))
                triggered_symbols.append(symbol)

                # Execute Order Engine & Risk Management with 3-Candle Micro Swing SL
                trade_res = await self.order_engine.execute_trade(
                    symbol=symbol,
                    side=direction,
                    candle_1=c1_1m,
                    candle_2=c2_1m,
                    candle_3=c3_1m,
                )

                if trade_res.get("status") in ("SUCCESS", "DRY_RUN"):
                    # One Trade at a Time: Stop checking remaining watchlist symbols once a position is opened
                    break

        for sym in triggered_symbols:
            ActiveWatchlist.pop(sym, None)

        return triggers


# Backward compatibility alias
TopSetupScannerPipeline = TwoTieredTradingPipeline


async def macro_15m_loop(pipeline: TwoTieredTradingPipeline, sleep_seconds: int = 900, run_once: bool = False) -> None:
    """Macro Tier Loop running every 15 minutes."""
    while True:
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print("==========================================")
        print(f"[{now_str}] 🌐 15M MACRO SCAN COMPLETE")
        print("==========================================")

        try:
            top_setups = await pipeline.execute_macro_scan()
            if top_setups:
                for cand in top_setups:
                    print(f"{cand.symbol} {cand.signal_type} (Score: {cand.composite_score})")
            else:
                print("No 15m macro candidates matched regime & 3-candle setup.")

            print(f"✅ Active Watchlist updated with {len(ActiveWatchlist)} pairs.\n")
        except Exception as e:
            print(f"Error in 15m macro loop: {e}", file=sys.stderr)

        if run_once:
            break

        await asyncio.sleep(sleep_seconds)


async def micro_1m_loop(pipeline: TwoTieredTradingPipeline, sleep_seconds: int = 60, run_once: bool = False) -> None:
    """Micro Tier Loop monitoring active watchlist every 60 seconds."""
    while True:
        if not run_once:
            await asyncio.sleep(sleep_seconds)

        has_pos, pos_info = await pipeline.order_engine.has_active_position()
        if has_pos:
            active_sym = pos_info.get("symbol") if pos_info else "UNKNOWN"
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now_str}] ⏸️ [TRADE GATE] Active position in {active_sym}. Skipping 1m triggers...")
            if run_once:
                break
            continue

        if not ActiveWatchlist:
            if run_once:
                break
            continue

        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{now_str}] 🔍 Monitoring {len(ActiveWatchlist)} Active Pairs...")

        try:
            triggers = await pipeline.execute_micro_scan()
            for sym, direction, ha_candle in triggers:
                print(f"🔥 [TRIGGER ALERT] {sym} {direction} | Strong 1m HA Candle Confirmed!")
        except Exception as e:
            print(f"Error in 1m micro loop: {e}", file=sys.stderr)

        if run_once:
            break


async def async_main():
    parser = argparse.ArgumentParser(description="Two-Tiered Asynchronous Pipeline Architecture (15m Macro + 1m Micro + Live Execution)")
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated list of symbols (e.g. BTCUSDT,ETHUSDT)")
    parser.add_argument("--top", type=int, default=10, help="Number of top candidates to output (default: 10)")
    parser.add_argument("--adx-min", type=float, default=25.0, help="Minimum ADX threshold (default: 25.0)")
    parser.add_argument("--concurrency", type=int, default=50, help="Parallel HTTP request limit (default: 50)")
    parser.add_argument("--wick-tolerance", type=float, default=0.01, help="Max wick ratio relative to body (default: 0.01 = 1%%)")
    parser.add_argument("--live", action="store_true", help="Enable live trading execution (default is dry-run)")
    parser.add_argument("--once", action="store_true", help="Run a single 15m macro scan + 1m micro scan pass and exit")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
        for name in ["stream_manager", "ha_engine", "strategy_signal", "regime_filter", "ranker", "order_execution"]:
            logging.getLogger(name).setLevel(logging.INFO)

    target_symbols = None
    if args.symbols:
        target_symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    is_live_mode = args.live or not config.DRY_RUN
    exchange_client = None
    if is_live_mode:
        exchange_client = await init_exchange()

    pipeline = TwoTieredTradingPipeline(
        symbols=target_symbols,
        interval_macro="15m",
        interval_micro="1m",
        wick_tolerance=args.wick_tolerance,
        adx_threshold=args.adx_min,
        concurrency_limit=args.concurrency,
        top_n=args.top,
        dry_run=not is_live_mode,
        exchange_client=exchange_client,
    )

    # Setup signal handlers for systemd SIGTERM / SIGINT shutdown
    loop = asyncio.get_running_loop()
    main_tasks: List[asyncio.Task] = []

    def _handle_shutdown(sig_name: str) -> None:
        print(f"\n🛑 [SYSTEMD] Shutdown signal ({sig_name}) received. Closing exchange connections safely.")
        for t in main_tasks:
            if not t.done():
                t.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _handle_shutdown, sig.name)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        # Global Account Sweep & Startup Recovery Guard: Clean orphan orders & attach monitor
        await pipeline.order_engine.sweep_orphaned_orders()
        await pipeline.order_engine.check_and_attach_startup_monitors()

        if args.once:
            await macro_15m_loop(pipeline, sleep_seconds=0, run_once=True)
            await micro_1m_loop(pipeline, sleep_seconds=0, run_once=True)
        else:
            task_macro = asyncio.create_task(macro_15m_loop(pipeline, sleep_seconds=900))
            task_micro = asyncio.create_task(micro_1m_loop(pipeline, sleep_seconds=60))
            main_tasks.extend([task_macro, task_micro])
            await asyncio.gather(task_macro, task_micro)
    except asyncio.CancelledError:
        print("🛑 [SYSTEMD] Main pipeline loop stopped cleanly.")
    finally:
        if exchange_client and hasattr(exchange_client, "close") and callable(exchange_client.close):
            try:
                res = exchange_client.close()
                if asyncio.iscoroutine(res):
                    await res
                print("🛑 [SYSTEMD] Exchange client connection closed successfully.")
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
