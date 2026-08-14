# Two-Tiered Binance Futures Algorithmic Trading System

A quantitative, multi-tiered algorithmic trading system connected to Binance Futures with:
- **30m Macro Trend Scan**: Scans 500+ pairs every 30 minutes with DMI (+DI/-DI), ADX(14) $\ge 25$, EMA 9/21 cross, and 3-Candle HA pattern filtering.
- **3m Micro Execution**: Polls active watchlist pairs on 3m candles for confirmed Heikin-Ashi transition entries.
- **Dynamic Volatility Sizing**: Stop Loss at $1.5 \times \text{ATR}(14)$ with a strict 1:3 Risk-to-Reward Ratio ($3.0 \times \text{SL}$).
- **Zero-Risk Local Paper Trading**: Simulates live fills, taker fees (0.10% round-trip), and real-time intrabar TP/SL hits against live public Binance market feeds.
- **Institutional Pre-Trade Risk Engine**: 80% free margin hard cap, dynamic Binance leverage querying (`/fapi/v1/leverageBracket`), and SL/TP hierarchy validation.
- **Anti-Orphan Dual Sweep**: Cleans regular and conditional algo orders using `/fapi/v1/allOpenOrders` and `/fapi/v1/algoOpenOrders`.

> 📘 **Full Architecture & Technical Details:** See [ARCHITECTURE.md](file:///home/sankar/Desktop/bot/ARCHITECTURE.md) for complete dataflow diagrams, state machine maps, and risk specifications.

---

## 📦 Setup & Installation

```bash
# Clone repository and create virtual environment
git clone <repo-url>
cd bot
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install exact scanned dependencies
pip install -r requirements.txt
```

---

## 🔑 Configuration (`config.py`)

Settings are managed in [`config.py`](file:///home/sankar/Desktop/bot/config.py):
- `PAPER_TRADING`: `True` (Default: zero-risk local simulation with live market feeds)
- `INTERVAL_MACRO`: `30m`
- `INTERVAL_MICRO`: `3m`
- `ADX_MIN`: `25.0`
- `ATR_MULTIPLIER`: `1.5`
- `RR_RATIO`: `3.0` (1:3 RR)
- `RISK_PERCENT`: `0.05` (5% virtual equity risk per trade)
- `VIRTUAL_INITIAL_BALANCE`: `10.0` ($10.00 USDT virtual wallet)

---

## 🚀 Execution Commands

### 1. Run Local Paper Trading (Zero Real-Money Risk)
```bash
# Run continuous paper trading
python3 main.py

# Run a single 30m macro scan + 3m micro check
python3 main.py --once
```

### 2. Run Diagnostic & Live Order Tests
```bash
# Diagnostic micro-lot SL/TP order placement and dual-endpoint cleanup test
python3 test_sltp_live.py --symbol DOGEUSDT --leverage 20

# Force-wipe all open and algo orders on Binance for a symbol
python3 test_cleanup.py --symbol DOGEUSDT
```

---

## 🧪 Automated Unit Test Suite

```bash
pytest -v
```
