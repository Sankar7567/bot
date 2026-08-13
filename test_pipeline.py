"""
Unit & Integration tests for Multi-Symbol Stream Manager & TopSetupScannerPipeline
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from models import StandardCandle, Signal, HACandle
from stream_manager import BinanceFuturesStreamManager
from ha_engine import HACalculator
from main import TopSetupScannerPipeline


def test_futures_stream_manager_seeding():
    """Test fast REST historical kline seeding in BinanceFuturesStreamManager."""
    async def _test():
        manager = BinanceFuturesStreamManager(
            symbols=["BTCUSDT", "ETHUSDT"], interval="15m", buffer_size=100
        )

        fake_klines = [
            [1000 + i * 900000, "100.0", "105.0", "95.0", "102.0", "10.0", 1000 + (i + 1) * 900000]
            for i in range(101)
        ]

        with patch("stream_manager.HAS_AIOHTTP", False), patch("urllib.request.urlopen") as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = str(fake_klines).replace("'", '"').encode("utf-8")
            mock_response.__enter__.return_value = mock_response
            mock_urlopen.return_value = mock_response

            history = await manager.scan_all_symbols_rest(symbols=["BTCUSDT", "ETHUSDT"], limit=100)

            assert "BTCUSDT" in history
            assert "ETHUSDT" in history
            assert len(history["BTCUSDT"]) == 100
            assert isinstance(history["BTCUSDT"][0], StandardCandle)

    asyncio.run(_test())


def test_top_setup_scanner_pipeline_integration():
    """End-to-end integration test of TopSetupScannerPipeline with 3-candle pattern sequence."""
    async def _test():
        pipeline = TopSetupScannerPipeline(
            symbols=["BTCUSDT"],
            interval="15m",
            wick_tolerance=0.005,
            adx_threshold=0.0,
            concurrency_limit=10,
            top_n=10,
        )

        # Generate HA candles directly to test 3-candle sequence:
        # Candle 1: Red HA candle
        # Candle 2: Weak Green HA candle (with noticeable lower wick)
        # Candle 3: Strong Green Trigger candle (zero lower wick)
        c1 = HACandle("BTCUSDT", 1000, 100.0, 101.0, 90.0, 92.0, 10.0)      # Red
        c2 = HACandle("BTCUSDT", 2000, 92.0, 100.0, 88.0, 98.0, 15.0)  # Weak Green (lower wick 92 - 88 = 4 > 6 * 0.005)
        c3 = HACandle("BTCUSDT", 3000, 98.0, 115.0, 98.0, 112.0, 20.0) # Strong Green (Low == Open)

        std_candles = [
            StandardCandle("BTCUSDT", 1000, 100.0, 101.0, 90.0, 92.0, 10.0),
            StandardCandle("BTCUSDT", 2000, 92.0, 100.0, 88.0, 98.0, 15.0),
            StandardCandle("BTCUSDT", 3000, 98.0, 115.0, 98.0, 112.0, 20.0),
        ]
        for i in range(35):
            std_candles.insert(0, StandardCandle("BTCUSDT", 500 - i * 900000, 100.0, 101.0, 90.0, 95.0, 10.0))

        with patch.object(
            pipeline.stream_manager,
            "scan_all_symbols_rest",
            new_callable=AsyncMock,
            return_value={"BTCUSDT": std_candles},
        ), patch.object(
            pipeline.ha_engine,
            "seed_symbol_history",
            return_value=[c1, c2, c3],
        ), patch.object(
            pipeline.ha_engine,
            "get_calculator",
            return_value=MagicMock(ha_buffer=[c1, c2, c3]),
        ):
            candidates = await pipeline.run_pipeline()

            assert len(candidates) == 1
            assert candidates[0].symbol == "BTCUSDT"
            assert candidates[0].signal_type == "BUY"
            assert candidates[0].composite_score > 0

    asyncio.run(_test())
