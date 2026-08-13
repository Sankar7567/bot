# Two-Tiered Binance Futures Live Algorithmic Trading System

A production-grade, two-tiered algorithmic trading system connected live to Binance Futures via CCXT with:
- **15m Macro Scan**: Scans 500+ pairs every 15 minutes with DMI (+DI/-DI), ADX 14, EMA 20/50/200, and 3-Candle HA Pattern Transition filtering.
- **1m Micro Monitoring**: Polls active watchlist pairs every 60s for 1m NEW Strong HA Transition entries.
- **Order Execution & Risk Engine**: Fixed 5% equity risk position sizing, max leverage adjustment, and 1:5 Risk-to-Reward SL/TP brackets.
- **One-Trade-At-A-Time Trade Gate**: Prevents trade stacking and over-leveraging.
- **Anti-Orphan Order Cleanup**: Automatically cancels remaining bracket orders when a position closes.
- **Startup Recovery Guard**: Automatically detects open positions on startup and attaches lifetime monitoring loops.

---

## 🔑 Configuration (`config.py`)

Credentials are configured in [`config.py`](file:///home/sankar/Desktop/bot/config.py):
- `DRY_RUN = False`
- `BINANCE_API_KEY`: Configured
- `BINANCE_SECRET_KEY`: Configured
- `USE_TESTNET`: `False` (Live Mainnet)
- `RISK_PERCENT`: `0.05` (5% per trade)
- `MAX_LEVERAGE`: `50` (50x max leverage)
- `RR_RATIO`: `5.0` (1:5 RR)

---

## 🚀 Execution & Monitoring Commands

### Live Bot Status:
The bot is currently running live in persistent background mode (`task-367`).

```bash
# Run live manually
python3 main.py --live

# Run single pass
python3 main.py --live --once
```

---

## 🧪 Unit Test Suite

```bash
pytest -v
```
