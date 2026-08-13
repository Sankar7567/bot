"""
Module 1: Multi-Symbol Stream Manager & REST Scanner (stream_manager.py)

Discovers active Binance USDT Perpetual Futures symbols, sanitizing out non-ASCII symbols.
Fetches historical completed 15m candles (50 candles) concurrently using aiohttp with Semaphore(50).
"""

import asyncio
import json
import logging
import urllib.parse
import urllib.request
import urllib.error
from typing import List, Dict, Callable, Awaitable, Union, Optional, Tuple
import websockets

try:
    import aiohttp
    HAS_AIOHTTP = True
except ImportError:
    HAS_AIOHTTP = False

from models import StandardCandle

logger = logging.getLogger(__name__)

CandleCallback = Union[
    Callable[[StandardCandle], Awaitable[None]],
    Callable[[StandardCandle], None],
]


STABLECOIN_BLACKLIST = {
    "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT",
    "BUSDUSDT", "EURUSDT", "AEURUSDT", "DAIUSDT"
}


class BinanceFuturesStreamManager:
    """
    Manages dynamic exchange discovery, ASCII sanitization, stablecoin filtering, and parallel REST candle ingestion
    for Binance Futures pairs.
    """

    def __init__(
        self,
        symbols: Optional[List[str]] = None,
        interval: str = "15m",
        buffer_size: int = 50,
        chunk_size: int = 200,
        rest_api_base: str = "https://fapi.binance.com",
        ws_api_base: str = "wss://fstream.binance.com",
    ):
        self.symbols = [s.upper() for s in symbols if s.isascii() and s.upper() not in STABLECOIN_BLACKLIST] if symbols else []
        self.interval = interval
        self.buffer_size = max(25, buffer_size)
        self.chunk_size = min(max(1, chunk_size), 200)
        self.rest_api_base = rest_api_base.rstrip("/")
        self.ws_api_base = ws_api_base.rstrip("/")

        self._callbacks: List[CandleCallback] = []
        self._running: bool = False
        self._ws_tasks: List[asyncio.Task] = []
        self.seeded_history: Dict[str, List[StandardCandle]] = {}

    def add_callback(self, callback: CandleCallback) -> None:
        """Register a callback for closed candle events."""
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def remove_callback(self, callback: CandleCallback) -> None:
        """Remove a registered callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    async def get_active_symbols(self, quote_asset: str = "USDT") -> List[str]:
        """
        Dynamically fetch active perpetual futures trading pairs from Binance Futures REST API.
        Filters out non-ASCII symbols (e.g., Chinese character pairs) and stablecoin pairs (e.g., USDCUSDT).
        """
        url = f"{self.rest_api_base}/fapi/v1/exchangeInfo"

        def _fetch_info() -> List[str]:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            active_symbols = []
            for item in data.get("symbols", []):
                sym = item.get("symbol", "")
                is_ascii = sym.isascii()
                is_usdt = item.get("quoteAsset") == quote_asset
                is_trading = item.get("status") == "TRADING"
                is_perpetual = item.get("contractType") == "PERPETUAL"
                is_not_stablecoin = sym not in STABLECOIN_BLACKLIST

                if sym and is_ascii and is_usdt and is_trading and is_perpetual and is_not_stablecoin:
                    active_symbols.append(sym)

            return active_symbols

        try:
            discovered = await asyncio.to_thread(_fetch_info)
            return discovered
        except Exception as e:
            logger.error(f"Failed to fetch Binance Futures exchange info: {e}")
            return []

    async def scan_all_symbols_rest(
        self,
        symbols: Optional[List[str]] = None,
        interval: Optional[str] = None,
        limit: int = 100,
        concurrency_limit: int = 50,
    ) -> Dict[str, List[StandardCandle]]:
        """
        Parallel REST batch fetcher for the last `limit` 15m candles across all active ASCII symbols.
        Uses aiohttp with Semaphore(50) and urllib.parse.quote for maximum speed and safety.
        """
        target_symbols = symbols if symbols else self.symbols
        if not target_symbols:
            target_symbols = await self.get_active_symbols()

        # Enforce ASCII check and STABLECOIN_BLACKLIST filter on target_symbols
        target_symbols = [s for s in target_symbols if s.isascii() and s not in STABLECOIN_BLACKLIST]

        use_interval = interval or self.interval
        fetch_limit = limit + 1
        sem = asyncio.Semaphore(concurrency_limit)
        history_map: Dict[str, List[StandardCandle]] = {}

        if HAS_AIOHTTP:
            async with aiohttp.ClientSession() as session:
                async def _fetch_one_aiohttp(sym: str) -> Tuple[str, List[StandardCandle]]:
                    safe_sym = urllib.parse.quote(sym)
                    url = f"{self.rest_api_base}/fapi/v1/klines?symbol={safe_sym}&interval={use_interval}&limit={fetch_limit}"
                    async with sem:
                        try:
                            async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                                if resp.status == 200:
                                    data = await resp.json()
                                    candles = [
                                        StandardCandle(
                                            symbol=sym,
                                            timestamp=int(item[0]),
                                            open=float(item[1]),
                                            high=float(item[2]),
                                            low=float(item[3]),
                                            close=float(item[4]),
                                            volume=float(item[5]),
                                        )
                                        for item in data
                                    ]
                                    if len(candles) > limit:
                                        candles = candles[:-1]
                                    return sym, candles
                        except Exception:
                            pass
                        return sym, []

                results = await asyncio.gather(*[_fetch_one_aiohttp(s) for s in target_symbols], return_exceptions=True)
                for res in results:
                    if isinstance(res, tuple) and len(res) == 2:
                        sym, klines = res
                        if klines:
                            history_map[sym] = klines
        else:
            import concurrent.futures

            def _fetch_one_urllib(sym: str) -> Tuple[str, List[StandardCandle]]:
                safe_sym = urllib.parse.quote(sym)
                url = f"{self.rest_api_base}/fapi/v1/klines?symbol={safe_sym}&interval={use_interval}&limit={fetch_limit}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        candles = [
                            StandardCandle(
                                symbol=sym,
                                timestamp=int(item[0]),
                                open=float(item[1]),
                                high=float(item[2]),
                                low=float(item[3]),
                                close=float(item[4]),
                                volume=float(item[5]),
                            )
                            for item in data
                        ]
                        if len(candles) > limit:
                            candles = candles[:-1]
                        return sym, candles
                except Exception:
                    return sym, []

            def _thread_pool_worker():
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency_limit) as executor:
                    return list(executor.map(_fetch_one_urllib, target_symbols))

            results = await asyncio.to_thread(_thread_pool_worker)
            for sym, klines in results:
                if klines:
                    history_map[sym] = klines

        self.seeded_history = history_map
        return history_map

    async def seed_all_symbols_history(
        self, symbols: List[str], limit: int = 50, concurrency_limit: int = 50
    ) -> Dict[str, List[StandardCandle]]:
        """Alias for scan_all_symbols_rest."""
        return await self.scan_all_symbols_rest(symbols=symbols, limit=limit, concurrency_limit=concurrency_limit)

    async def _notify_callbacks(self, candle: StandardCandle) -> None:
        """Dispatch closed candle event to registered callbacks."""
        for cb in self._callbacks:
            try:
                res = cb(candle)
                if asyncio.iscoroutine(res) or isinstance(res, asyncio.Future):
                    await res
            except Exception:
                pass

    async def _run_multiplex_stream(self, symbol_chunk: List[str]) -> None:
        """Listens to a single multiplexed Binance WebSocket connection."""
        stream_names = [f"{s.lower()}@kline_{self.interval}" for s in symbol_chunk]
        streams_param = "/".join(stream_names)
        ws_url = f"{self.ws_api_base}/stream?streams={streams_param}"

        backoff = 1.0
        max_backoff = 60.0

        while self._running:
            try:
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                    backoff = 1.0
                    async for message in ws:
                        if not self._running:
                            break

                        payload = json.loads(message)
                        data = payload.get("data", payload)
                        kline_data = data.get("k", {})

                        if not kline_data.get("x", False):
                            continue

                        symbol = kline_data.get("s", "").upper()
                        if not symbol.isascii():
                            continue

                        candle = StandardCandle(
                            symbol=symbol,
                            timestamp=int(kline_data.get("t")),
                            open=float(kline_data.get("o")),
                            high=float(kline_data.get("h")),
                            low=float(kline_data.get("l")),
                            close=float(kline_data.get("c")),
                            volume=float(kline_data.get("v")),
                        )
                        await self._notify_callbacks(candle)

            except asyncio.CancelledError:
                break
            except Exception:
                if not self._running:
                    break
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

    async def start(self) -> None:
        """Start streaming manager."""
        if self._running:
            return
        self._running = True

        if not self.symbols:
            self.symbols = await self.get_active_symbols()

        await self.scan_all_symbols_rest(self.symbols, limit=self.buffer_size)

        chunks = [self.symbols[i : i + self.chunk_size] for i in range(0, len(self.symbols), self.chunk_size)]
        self._ws_tasks = [asyncio.create_task(self._run_multiplex_stream(chunk)) for chunk in chunks]
        await asyncio.gather(*self._ws_tasks, return_exceptions=True)

    async def stop(self) -> None:
        """Stop streaming tasks."""
        self._running = False
        for task in self._ws_tasks:
            if not task.done():
                task.cancel()
        if self._ws_tasks:
            await asyncio.gather(*self._ws_tasks, return_exceptions=True)
        self._ws_tasks.clear()
