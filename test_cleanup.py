"""
Diagnostic Tool: Direct Binance Endpoint Order Cleanup (test_cleanup.py)

Forces direct REST calls to Binance USD-M Futures:
1. Standard CCXT Open Order List Sweep
2. Direct DELETE /fapi/v1/allOpenOrders (Standard Limit / Stop orders)
3. Direct DELETE /fapi/v1/algoOpenOrders (Conditional SL / TP Trigger Orders)
"""

import sys
import asyncio
import argparse
import ccxt.async_support as ccxt
import config


async def init_exchange():
    """Instantiate CCXT Binance USD-M Futures exchange client."""
    if not config.BINANCE_API_KEY or config.BINANCE_API_KEY == "YOUR_API_KEY_HERE":
        print("❌ Error: No valid BINANCE_API_KEY found in config.py.")
        return None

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


async def force_wipe_all_symbol_orders(exchange, symbol: str) -> bool:
    """
    Wipes both standard open orders and conditional SL/TP algo orders 
    using direct REST endpoints to prevent orphaned order bugs.
    """
    if not exchange:
        print("❌ Exchange not initialized.")
        return False

    try:
        raw_symbol = symbol.replace("/", "").split(":")[0]
        try:
            market = exchange.market(symbol)
            if isinstance(market, dict):
                raw_symbol = market.get('id', raw_symbol)
            else:
                raw_symbol = market['id']
        except Exception:
            pass

        print(f"\n==================================================")
        print(f"🧹 [STARTING HARD CLEANUP] Target Symbol: {symbol} (Raw: {raw_symbol})")
        print(f"==================================================")

        # 1. CCXT Standard Open Orders Sweep
        print(f"🧹 [1/3] Sweeping CCXT open order list for {symbol}...")
        try:
            open_orders = await exchange.fetch_open_orders(symbol)
            if not open_orders:
                print(f"  └─ No active orders returned by fetch_open_orders({symbol}).")
            for order in open_orders:
                try:
                    order_id = order['id'] if isinstance(order, dict) else getattr(order, 'id', None)
                    if order_id is not None:
                        await exchange.cancel_order(order_id, symbol)
                        print(f"  └─ Canceled Order ID: {order_id} ({order.get('type', 'ORDER')})")
                except Exception as e:
                    print(f"  └─ ⚠️ Failed to cancel order {order.get('id')}: {e}")
        except Exception as e:
            print(f"  └─ ⚠️ CCXT open orders sweep notice: {e}")

        # 2. Direct DELETE /fapi/v1/allOpenOrders (Standard Limit & Stop Orders)
        print(f"🧹 [2/3] Wiping standard open orders via DELETE /fapi/v1/allOpenOrders...")
        try:
            if hasattr(exchange, "fapiPrivate_delete_allopenorders"):
                res = await exchange.fapiPrivate_delete_allopenorders({'symbol': raw_symbol})
                print(f"  └─ Standard open orders cleared. Response: {res}")
            elif hasattr(exchange, "fapiPrivateDeleteAllOpenOrders"):
                res = await exchange.fapiPrivateDeleteAllOpenOrders({'symbol': raw_symbol})
                print(f"  └─ Standard open orders cleared. Response: {res}")
        except Exception as e:
            print(f"  └─ Direct delete notice: {e}")

        # 3. Direct DELETE /fapi/v1/algoOpenOrders (Conditional SL & TP Trigger Orders)
        print(f"🧹 [3/3] Wiping conditional/algo SL/TP orders via DELETE /fapi/v1/algoOpenOrders...")
        try:
            if hasattr(exchange, "fapiPrivate_delete_algoopenorders"):
                res = await exchange.fapiPrivate_delete_algoopenorders({'symbol': raw_symbol})
                print(f"  └─ Algo conditional orders cleared. Response: {res}")
            elif hasattr(exchange, "fapiPrivateDeleteAlgoOpenOrders"):
                res = await exchange.fapiPrivateDeleteAlgoOpenOrders({'symbol': raw_symbol})
                print(f"  └─ Algo conditional orders cleared. Response: {res}")
        except Exception as e:
            print(f"  └─ Algo delete notice: {e}")

        # Verification check
        remaining_orders = await exchange.fetch_open_orders(symbol)
        print(f"\n📊 [CLEANUP VERIFICATION] Remaining Open Orders for {symbol}: {len(remaining_orders)}")
        if len(remaining_orders) == 0:
            print(f"✅ [SUCCESS] 0 open orders remaining on {symbol}!")
        else:
            print(f"⚠️ [WARNING] {len(remaining_orders)} orders still reported by exchange.")

        print(f"==================================================\n")
        return len(remaining_orders) == 0

    except Exception as e:
        print(f"❌ Critical exception during order cleanup for {symbol}: {e}")
        return False


async def main():
    parser = argparse.ArgumentParser(description="Force wipe all regular and algo open orders on Binance Futures")
    parser.add_argument("--symbol", type=str, default="DIAUSDT", help="Symbol to wipe (e.g. DIAUSDT, DOGEUSDT)")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    if "/" not in symbol and "USDT" in symbol:
        symbol = symbol.replace("USDT", "/USDT:USDT")

    exchange = await init_exchange()
    if not exchange:
        sys.exit(1)

    try:
        await exchange.load_markets()
        await force_wipe_all_symbol_orders(exchange, symbol)
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
