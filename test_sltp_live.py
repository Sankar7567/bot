"""
Diagnostic Suite: Real-Account Dummy SL/TP Execution & Dual-Endpoint Cleanup Test (test_sltp_live.py)

Automated live diagnostic flow:
1. Connects to Binance USD-M Futures with authenticated CCXT client.
2. Selects a liquid pair (default: DOGE/USDT:USDT) and fetches ticker/balance.
3. Sets 20x leverage and calculates micro-lot quantity (~$5.50 min notional, ~$0.28 margin).
4. Executes Market BUY entry order.
5. Places STOP_MARKET (-0.5%) and TAKE_PROFIT_MARKET (+1.0%) bracket orders.
6. Queries active orders from both standard and conditional endpoints to verify attachment.
7. Immediately closes the test position at Market price (ReduceOnly).
8. Calls direct dual-endpoint cleanup (CCXT loop + /fapi/v1/allOpenOrders + /fapi/v1/algoOpenOrders).
9. Verifies that 0 open orders and 0 positions remain on Binance.
"""

import sys
import asyncio
import argparse
import ccxt.async_support as ccxt
import config
from test_cleanup import force_wipe_all_symbol_orders, init_exchange


async def run_live_sltp_diagnostic(symbol_input: str = "DOGE/USDT:USDT", leverage: int = 20):
    symbol = symbol_input
    if "/" not in symbol and "USDT" in symbol:
        symbol = symbol.replace("USDT", "/USDT:USDT")

    raw_symbol = symbol.replace("/", "").split(":")[0]

    print("==================================================")
    print("🧪 [BINANCE FUTURES LIVE SL/TP & CLEANUP DIAGNOSTIC]")
    print(f"Target Symbol: {symbol} (Raw: {raw_symbol})")
    print(f"Target Leverage: {leverage}x")
    print("==================================================")

    exchange = await init_exchange()
    if not exchange:
        print("❌ Could not initialize Binance Futures exchange client.")
        return False

    try:
        # 1. Load markets & fetch free balance
        await exchange.load_markets()
        market = exchange.market(symbol)
        raw_symbol = market.get('id', raw_symbol)

        balance_data = await exchange.fetch_balance()
        usdt_info = balance_data.get("USDT", {})
        free_usdt = float(usdt_info.get("free", 0.0) or 0.0)
        total_usdt = float(usdt_info.get("total", 0.0) or 0.0)
        print(f"\n💰 Account Equity: ${total_usdt:.4f} USDT | Free Available: ${free_usdt:.4f} USDT")

        if free_usdt < 0.35:
            print(f"⚠️ [WARNING] Free balance (${free_usdt:.4f} USDT) is very low. Needs at least ~$0.35 USDT for micro-lot test.")

        # 2. Fetch current ticker price
        ticker = await exchange.fetch_ticker(symbol)
        entry_price = float(ticker.get('last') or ticker.get('close') or 0.0)
        if entry_price <= 0:
            print(f"❌ Invalid ticker price received for {symbol}: {entry_price}")
            return False

        print(f"📈 Current Market Price for {symbol}: ${entry_price:.5f}")

        # 3. Calculate minimum allowable micro-lot ($5.50 USDT notional to safely exceed Binance $5 minimum)
        target_notional = 5.50
        raw_qty = target_notional / entry_price
        formatted_qty = float(exchange.amount_to_precision(symbol, raw_qty))
        actual_notional = formatted_qty * entry_price
        required_margin = actual_notional / leverage

        print(f"📊 Micro-Lot Size: {formatted_qty} (Notional: ${actual_notional:.2f} USDT, Est. Margin: ${required_margin:.3f} USDT)")

        # 4. Set Leverage
        try:
            await exchange.set_leverage(leverage, symbol)
            print(f"⚡ [LEVERAGE SET] Applied {leverage}x leverage on {symbol}.")
        except Exception as lev_err:
            print(f"⚠️ Leverage adjustment notice: {lev_err}")

        # 5. Clean up any existing leftover orders before test
        print("\n🧹 Pre-test sweep: Ensuring clean slate...")
        await force_wipe_all_symbol_orders(exchange, symbol)

        # 6. Execute Live Market BUY Entry Order
        print(f"\n🚀 [STEP 1/5] Executing Market BUY entry for {formatted_qty} {raw_symbol}...")
        entry_order = await exchange.create_order(
            symbol=symbol,
            type="MARKET",
            side="buy",
            amount=formatted_qty,
        )
        entry_order_id = entry_order.get('id', 'N/A')
        print(f"✅ Market BUY Filled! Order ID: {entry_order_id}")

        # 7. Compute Tight SL (-0.5%) and TP (+1.0%) Prices
        sl_price_raw = entry_price * 0.995  # -0.5% below entry
        tp_price_raw = entry_price * 1.010  # +1.0% above entry
        formatted_sl = float(exchange.price_to_precision(symbol, sl_price_raw))
        formatted_tp = float(exchange.price_to_precision(symbol, tp_price_raw))

        print(f"\n🎯 [STEP 2/5] Placing Bracket Conditional Orders:")
        print(f"  └─ Stop Loss (STOP_MARKET): ${formatted_sl:.5f} (-0.50%)")
        print(f"  └─ Take Profit (TAKE_PROFIT_MARKET): ${formatted_tp:.5f} (+1.00%)")

        sl_order = await exchange.create_order(
            symbol=symbol,
            type="STOP_MARKET",
            side="sell",
            amount=formatted_qty,
            params={"stopPrice": formatted_sl, "reduceOnly": True},
        )
        print(f"✅ Stop Loss Order Attached! ID: {sl_order.get('id')}")

        tp_order = await exchange.create_order(
            symbol=symbol,
            type="TAKE_PROFIT_MARKET",
            side="sell",
            amount=formatted_qty,
            params={"stopPrice": formatted_tp, "reduceOnly": True},
        )
        print(f"✅ Take Profit Order Attached! ID: {tp_order.get('id')}")

        # 8. Query and Verify Open Orders on Exchange
        print(f"\n🔍 [STEP 3/5] Querying active open orders from exchange...")
        open_orders = await exchange.fetch_open_orders(symbol)
        print(f"  └─ Found {len(open_orders)} open order(s) on {symbol}:")
        for o in open_orders:
            print(f"     • ID: {o.get('id')} | Type: {o.get('type')} | StopPrice: {o.get('stopPrice')} | Side: {o.get('side')}")

        # 9. Close the Dummy Position at Market Price
        print(f"\n🚪 [STEP 4/5] Closing dummy position at Market Price (ReduceOnly)...")
        close_order = await exchange.create_order(
            symbol=symbol,
            type="MARKET",
            side="sell",
            amount=formatted_qty,
            params={"reduceOnly": True},
        )
        print(f"✅ Market Close Executed! ID: {close_order.get('id')}")

        # 10. Execute Direct Dual-Endpoint Cleanup (Wipe SL/TP Algo Orders)
        print(f"\n🧹 [STEP 5/5] Executing force dual-endpoint cleanup routine...")
        cleanup_success = await force_wipe_all_symbol_orders(exchange, symbol)

        # 11. Final Verification of 0 Open Orders and 0 Positions
        final_orders = await exchange.fetch_open_orders(symbol)
        positions = await exchange.fetch_positions([symbol])
        pos_contracts = 0.0
        for p in positions:
            sym_check = p.get('symbol', '').replace("/", "").split(":")[0]
            if sym_check == raw_symbol:
                pos_contracts = abs(float(p.get('contracts', p.get('positionAmt', 0.0)) or 0.0))

        print("\n==================================================")
        print("📋 [FINAL AUDIT VERIFICATION REPORT]")
        print("--------------------------------------------------")
        print(f"Open Orders Remaining: {len(final_orders)} (Expected: 0)")
        print(f"Open Position Contracts Remaining: {pos_contracts} (Expected: 0.0)")
        if len(final_orders) == 0 and pos_contracts == 0.0:
            print("🎉 [TEST PASSED] SL/TP Placement and Dual-Endpoint Cleanup Verified Successfully!")
        else:
            print("⚠️ [AUDIT WARNING] Lingering orders or contracts detected.")
        print("==================================================\n")

        return len(final_orders) == 0 and pos_contracts == 0.0

    except Exception as e:
        print(f"\n❌ [DIAGNOSTIC ERROR] Live test failed with exception: {e}")
        import traceback
        traceback.print_exc()

        # Emergency cleanup fallback
        print("\n🚨 Triggering emergency cleanup sweep after error...")
        try:
            await force_wipe_all_symbol_orders(exchange, symbol)
        except Exception:
            pass
        return False

    finally:
        await exchange.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Binance Futures SL/TP & Cleanup Diagnostic Suite")
    parser.add_argument("--symbol", type=str, default="DOGE/USDT:USDT", help="Symbol to test (default: DOGE/USDT:USDT)")
    parser.add_argument("--leverage", type=int, default=20, help="Leverage multiplier (default: 20)")
    args = parser.parse_args()

    asyncio.run(run_live_sltp_diagnostic(symbol_input=args.symbol, leverage=args.leverage))
