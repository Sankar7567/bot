"""
Unit tests for Module: Standalone Order Execution, Risk & Trade Lifetime Engine (order_execution.py)
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock
from models import HACandle, StandardCandle
from order_execution import OrderExecutionEngine


@pytest.fixture
def execution_engine():
    return OrderExecutionEngine(dry_run=True, risk_pct=0.05, default_account_balance=1000.0, max_leverage=50)


def test_3candle_micro_swing_sl_sell_master_prompt_example(execution_engine, capsys):
    """Test 3-Candle Micro Swing High SL and 1:5 RR for SELL trade matching Master Prompt example."""
    c1 = HACandle("XAUTUSDT", 1000, 2412.00, 2414.12, 2410.00, 2411.00, 10.0)
    c2 = HACandle("XAUTUSDT", 2000, 2411.00, 2412.00, 2409.00, 2410.00, 10.0)
    c3 = HACandle("XAUTUSDT", 3000, 2410.00, 2410.50, 2408.00, 2410.50, 10.0)

    params = execution_engine.calculate_trade_parameters(
        symbol="XAUTUSDT",
        side="SELL",
        candle_1=c1,
        candle_2=c2,
        candle_3=c3,
        account_balance=1000.0,
    )

    assert params["symbol"] == "XAUTUSDT"
    assert params["side"] == "SELL"
    assert params["account_balance"] == 1000.0
    assert params["risk_usd"] == 50.0
    assert params["entry_price"] == 2410.50
    assert params["sl_price"] == 2414.12  # max(2414.12, 2412.00, 2410.50)
    assert params["effective_sl_distance"] == 3.62  # 2414.12 - 2410.50
    assert params["tp_price"] == 2392.40  # 2410.50 - 5.0 * 3.62
    assert params["quantity"] == 13.8122  # 50.0 / 3.62 = 13.81215... rounded to 13.8122
    assert params["rr_ratio"] == "1:5.0"

    # Test output execution logging (DEMO mode)
    execution_engine._log_execution_summary(params, status="Executed Successfully (DRY-RUN - No Real Money Used).", is_live=False, log_filepath="trades_log.csv")
    captured = capsys.readouterr().out
    assert "🧪 [DEMO / DRY-RUN] XAUTUSDT SELL" in captured
    assert "Simulated Balance: $1,000.00 USDT" in captured
    assert "Entry Price: 2,410.50" in captured
    assert "3-Candle Swing High SL: 2,414.12 (Distance: $3.62 / 0.150%)" in captured
    assert "Take Profit Price (1:5.0 RR): 2,392.40 (Reward: $18.10)" in captured
    assert "Order Quantity: 13.812 XAUT" in captured
    assert "Logged to: trades_log.csv" in captured

    # Test output execution logging (LIVE mode)
    execution_engine._log_execution_summary(params, status="🚀 LIVE ORDER PLACED ON BINANCE FUTURES (SL & TP Attached).", is_live=True, log_filepath="trades_log.csv")
    captured_live = capsys.readouterr().out
    assert "🔴 [REAL LIVE TRADING] XAUTUSDT SELL" in captured_live
    assert "Real Account Free Balance: $1,000.00 USDT" in captured_live
    assert "Logged to: trades_log.csv" in captured_live


def test_3candle_micro_swing_sl_buy(execution_engine):
    """Test 3-Candle Micro Swing Low SL and 1:5 RR for BUY trade."""
    c1 = StandardCandle("BTCUSDT", 1000, 100.0, 105.0, 95.0, 102.0, 10.0)
    c2 = StandardCandle("BTCUSDT", 2000, 102.0, 106.0, 93.0, 104.0, 10.0)
    c3 = StandardCandle("BTCUSDT", 3000, 104.0, 110.0, 100.0, 108.0, 10.0)

    params = execution_engine.calculate_trade_parameters(
        symbol="BTCUSDT",
        side="BUY",
        candle_1=c1,
        candle_2=c2,
        candle_3=c3,
        account_balance=1000.0,
    )

    assert params["symbol"] == "BTCUSDT"
    assert params["side"] == "BUY"
    assert params["entry_price"] == 108.0  # c3.close
    assert params["sl_price"] == 93.0  # min(95.0, 93.0, 100.0)
    assert params["effective_sl_distance"] == 15.0  # 108.0 - 93.0
    assert params["tp_price"] == 183.0  # 108.0 + 5.0 * 15.0
    assert params["quantity"] == 3.3333  # 50.0 / 15.0


def test_extreme_micro_volatility_compression_fallback_buffer(execution_engine):
    """
    Test Extreme Micro Volatility Compression edge case:
    When 3 candles are flat/tight (raw_sl_distance < min_sl_distance),
    enforce 0.15% minimum distance buffer safety net and re-adjust SL/TP without division-by-zero errors.
    """
    c1 = HACandle("ETHUSDT", 1000, 2000.0, 2000.01, 1999.99, 2000.0, 10.0)
    c2 = HACandle("ETHUSDT", 2000, 2000.0, 2000.01, 2000.00, 2000.0, 10.0)
    c3 = HACandle("ETHUSDT", 3000, 2000.0, 2000.00, 2000.00, 2000.0, 10.0)

    # For BUY: raw min low = 1999.99 -> raw distance = 0.01 < min_sl_distance (3.0)
    params_buy = execution_engine.calculate_trade_parameters(
        symbol="ETHUSDT",
        side="BUY",
        candle_1=c1,
        candle_2=c2,
        candle_3=c3,
        account_balance=1000.0,
    )

    assert params_buy["entry_price"] == 2000.0
    assert params_buy["min_sl_distance"] == 3.0  # 2000.0 * 0.0015
    assert params_buy["effective_sl_distance"] == 3.0
    assert params_buy["sl_price"] == 1997.0  # 2000.0 - 3.0
    assert params_buy["tp_price"] == 2015.0  # 2000.0 + 5.0 * 3.0
    assert params_buy["quantity"] == 16.6667  # 50.0 / 3.0

    # For SELL: raw max high = 2000.01 -> raw distance = 0.01 < min_sl_distance (3.0)
    params_sell = execution_engine.calculate_trade_parameters(
        symbol="ETHUSDT",
        side="SELL",
        candle_1=c1,
        candle_2=c2,
        candle_3=c3,
        account_balance=1000.0,
    )

    assert params_sell["entry_price"] == 2000.0
    assert params_sell["effective_sl_distance"] == 3.0
    assert params_sell["sl_price"] == 2003.0  # 2000.0 + 3.0
    assert params_sell["tp_price"] == 1985.0  # 2000.0 - 5.0 * 3.0
    assert params_sell["quantity"] == 16.6667  # 50.0 / 3.0


def test_legacy_single_candle_trade_parameter_calculation(execution_engine):
    """Test backward compatibility fallback for single-candle / direct price input."""
    params = execution_engine.calculate_trade_parameters(
        symbol="OPENUSDT",
        side="BUY",
        entry_price=100.0,
        prev_candle_low=98.0,
        prev_candle_high=102.0,
        account_balance=1000.0,
    )

    assert params["symbol"] == "OPENUSDT"
    assert params["side"] == "BUY"
    assert params["account_balance"] == 1000.0
    assert params["risk_usd"] == 50.0
    assert params["sl_price"] == 98.0
    assert params["effective_sl_distance"] == 2.0
    assert params["tp_price"] == 110.0
    assert params["quantity"] == 25.0


def test_trade_gate_locking_and_duplicate_prevention(execution_engine):
    """Test that active position locks trade gate and prevents duplicate trade execution."""
    async def _test():
        c1 = HACandle("PLUMEUSDT", 1000, 10.0, 10.5, 9.5, 10.0, 10.0)
        c2 = HACandle("PLUMEUSDT", 2000, 10.0, 10.5, 9.5, 10.0, 10.0)
        c3 = HACandle("PLUMEUSDT", 3000, 10.0, 10.5, 9.5, 10.0, 10.0)

        res1 = await execution_engine.execute_trade(
            symbol="PLUMEUSDT",
            side="BUY",
            candle_1=c1,
            candle_2=c2,
            candle_3=c3,
            account_balance=1000.0,
        )
        assert res1["status"] == "DRY_RUN"
        assert execution_engine.active_trade_lock is True

        # Second trade attempt MUST be rejected by Trade Gate Lock
        res2 = await execution_engine.execute_trade(
            symbol="BTCUSDT",
            side="SELL",
            candle_1=c1,
            candle_2=c2,
            candle_3=c3,
            account_balance=1000.0,
        )
        assert res2["status"] == "LOCKED"
        assert "Trade gate active" in res2["details"]

    asyncio.run(_test())


def test_force_cancel_all_symbol_orders_direct_endpoint():
    """Test force_cancel_all_symbol_orders calling direct Binance DELETE /fapi/v1/allOpenOrders endpoint."""
    async def _test():
        mock_client = AsyncMock()
        mock_client.market = MagicMock(return_value={"id": "TRIALUSDT"})
        mock_client.fapiPrivate_delete_allopenorders = AsyncMock()

        engine = OrderExecutionEngine(exchange_client=mock_client, dry_run=False)
        success = await engine.force_cancel_all_symbol_orders("TRIALUSDT")

        assert success is True
        mock_client.fapiPrivate_delete_allopenorders.assert_called_once_with({"symbol": "TRIALUSDT"})

    asyncio.run(_test())


def test_global_account_sweep_strategy():
    """
    Test Global Account Sweep Strategy:
    When active position is IOTXUSDT, but TRIALUSDT has an open conditional Take Profit order (no active position),
    sweep_orphaned_orders MUST detect TRIALUSDT as an orphan and force cancel it.
    """
    async def _test():
        mock_client = AsyncMock()
        # Active positions: only IOTXUSDT has open contracts
        mock_client.fetch_positions = AsyncMock(return_value=[
            {"symbol": "IOTXUSDT", "contracts": 5000.0, "notional": 250.0},
            {"symbol": "TRIALUSDT", "contracts": 0.0, "notional": 0.0},
        ])
        # Open orders on exchange: open TP order exists for TRIALUSDT
        mock_client.fetch_open_orders = AsyncMock(return_value=[
            {"symbol": "IOTXUSDT", "type": "STOP_MARKET", "id": "101"},
            {"symbol": "TRIALUSDT", "type": "TAKE_PROFIT_MARKET", "id": "102"},  # Orphan!
        ])
        mock_client.market = MagicMock(side_effect=lambda s: {"id": s})
        mock_client.fapiPrivate_delete_allopenorders = AsyncMock()

        engine = OrderExecutionEngine(exchange_client=mock_client, dry_run=False)
        cancelled = await engine.sweep_orphaned_orders()

        assert "TRIALUSDT" in cancelled
        mock_client.fapiPrivate_delete_allopenorders.assert_called_once_with({"symbol": "TRIALUSDT"})

    asyncio.run(_test())


def test_anti_orphan_monitor_cleanup():
    """Test background Anti-Orphan monitor calling force_cancel_all_symbol_orders when position closes."""
    async def _test():
        mock_client = AsyncMock()
        mock_client.fetch_positions = AsyncMock(side_effect=[
            [{"symbol": "PLUMEUSDT", "contracts": 100.0}],  # 1st check: open
            []  # 2nd check: closed
        ])
        mock_client.fetch_open_orders = AsyncMock(return_value=[])
        mock_client.market = MagicMock(return_value={"id": "PLUMEUSDT"})
        mock_client.fapiPrivate_delete_allopenorders = AsyncMock()

        engine = OrderExecutionEngine(exchange_client=mock_client, dry_run=False)

        # Run monitor loop for 1 cycle
        await engine.monitor_active_trade("PLUMEUSDT", poll_interval=0.01)

        mock_client.fapiPrivate_delete_allopenorders.assert_called_with({"symbol": "PLUMEUSDT"})
        assert engine.active_trade_lock is False

    asyncio.run(_test())


