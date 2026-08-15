"""
Global Configuration & Binance Futures API Settings (config.py)

Zero-Risk Local Paper Trading Mode on Live Binance Market Data:
- 30m Macro Trend & 3m Micro Trigger Stack
- Dynamic 1.5x ATR Stop Loss & 1:3 Risk-to-Reward Ratio
- Virtual Local Wallet Sizing & Realistic Taker Fee Accounting
"""

import os

# Set PAPER_TRADING to True to run local simulations with live exchange market data (Zero Real Money Risk)
PAPER_TRADING = os.getenv("PAPER_TRADING", "True").lower() in ("true", "1", "t")

# Set DRY_RUN to False ONLY if live order submission to Binance is explicitly enabled
DRY_RUN = os.getenv("DRY_RUN", "False").lower() in ("false", "0", "f") if not PAPER_TRADING else True

# Binance API Credentials (Used for market feeds and optionally for live execution)
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "acG9Vr05RpTLYczednK9LqH94tSK8OwALkD2VvfiKAgSz64Q5SPgdun22bjwjFTE")
BINANCE_SECRET_KEY = os.getenv("BINANCE_SECRET_KEY", "CI8Fgq5ZyNtRuXbtoRntFoyidr6HoHo99YJBs5CNgywQHLaqhi2irosuUNt4X9F4")

# Binance Futures Settings
USE_TESTNET = os.getenv("USE_TESTNET", "False").lower() in ("true", "1", "t")

# Timeframe Architecture Settings (30m Macro / 3m Micro Stack)
INTERVAL_MACRO = os.getenv("INTERVAL_MACRO", "30m")  # 30-minute Macro Trend Scanner
INTERVAL_MICRO = os.getenv("INTERVAL_MICRO", "3m")    # 3-minute Micro Execution Trigger

# Strategy & Volatility Parameters
ADX_MIN = float(os.getenv("ADX_MIN", "25.0"))
ATR_PERIOD = int(os.getenv("ATR_PERIOD", "14"))
ATR_MULTIPLIER = float(os.getenv("ATR_MULTIPLIER", "1.5"))  # 1.5x ATR Stop Loss
RR_RATIO = float(os.getenv("RR_RATIO", "3.0"))              # 1:3 Risk-to-Reward Ratio
RISK_PERCENT = float(os.getenv("RISK_PERCENT", "0.05"))      # 5% Virtual Equity Risk per trade
MAX_LEVERAGE = int(os.getenv("MAX_LEVERAGE", "50"))          # 50x max allowable leverage
VIRTUAL_INITIAL_BALANCE = float(os.getenv("VIRTUAL_INITIAL_BALANCE", "10.0"))  # $10.00 USDT virtual wallet
DEFAULT_BALANCE = VIRTUAL_INITIAL_BALANCE

# Persistent Trade Log & State Files
TRADES_LOG_FILE = os.getenv("TRADES_LOG_FILE", "trades_log.csv")
STATE_FILE = os.getenv("STATE_FILE", "state.json")
DB_FILE = os.getenv("DB_FILE", "trading_history.db")

# Heartbeat Interval
HEARTBEAT_INTERVAL_SECONDS = int(os.getenv("HEARTBEAT_INTERVAL_SECONDS", "600"))  # 10 minutes (600s)
