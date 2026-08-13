"""
Global Configuration & Binance Futures API Settings (config.py)
"""

import os

# Set DRY_RUN to False to enable live Binance Futures trading
DRY_RUN = os.getenv("DRY_RUN", "False").lower() in ("false", "0", "f")

# Binance API Credentials
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "acG9Vr05RpTLYczednK9LqH94tSK8OwALkD2VvfiKAgSz64Q5SPgdun22bjwjFTE")
BINANCE_SECRET_KEY = os.getenv("BINANCE_SECRET_KEY", "CI8Fgq5ZyNtRuXbtoRntFoyidr6HoHo99YJBs5CNgywQHLaqhi2irosuUNt4X9F4")

# Binance Futures Settings
USE_TESTNET = os.getenv("USE_TESTNET", "False").lower() in ("true", "1", "t")

# Risk & Execution Parameters
RISK_PERCENT = float(os.getenv("RISK_PERCENT", "0.05"))  # 5% equity risk per trade
MAX_LEVERAGE = int(os.getenv("MAX_LEVERAGE", "50"))      # 50x max leverage
RR_RATIO = float(os.getenv("RR_RATIO", "5.0"))           # 1:5 Risk-to-Reward ratio
DEFAULT_BALANCE = float(os.getenv("DEFAULT_BALANCE", "1000.0"))

# Persistent Trade Log File
TRADES_LOG_FILE = os.getenv("TRADES_LOG_FILE", "trades_log.csv")

