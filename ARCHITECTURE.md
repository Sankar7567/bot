# System Architecture & Technical Specification

## 1. Executive Summary

This repository contains an asynchronous algorithmic trading engine engineered for **Binance USDⓈ-M Futures**. The system operates on a **Two-Tiered Timeframe Stack (30m Macro Trend / 3m Micro Execution)** with **Dynamic 1.5x ATR Volatility Sizing**, **1:3 Risk-to-Reward Ratio**, and a **Zero-Risk Local Paper Trading Engine** driven by real-time public market feeds.

```mermaid
graph TD
    subgraph "Tier 1: 30m Macro Scanner (Every 30m)"
        A["Binance Futures REST API (500+ Pairs)"] --> B["BinanceFuturesStreamManager"]
        B --> C["RegimeFilter (ADX >= 25 & EMA 9/21 Cross)"]
        C --> D["MultiSymbolHAEngine (30m Heikin-Ashi)"]
        D --> E["StrategySignalDetector (3-Candle Pivot Pattern)"]
        E --> F["RankerEngine (RVOL + ADX + Body/ATR Score)"]
        F --> G["Active Watchlist (Top 10 Ranked Pairs)"]
    end

    subgraph "Tier 2: 3m Micro Execution Loop (Every 3m)"
        G --> H["Micro 3m Candle Fetch"]
        H --> I["MultiSymbolHAEngine (3m Heikin-Ashi)"]
        I --> J["verify_3m_new_trigger (Fresh Transition)"]
        J --> K["calculate_atr (3m ATR-14 Volatility)"]
        K --> L{"Active Trade Gate / Position Open?"}
    end

    subgraph "Tier 3: Execution & Trade Lifetime"
        L -->|No Position & Valid Signal| M["RiskManager (5% Risk, 1.5x ATR SL, 1:3 RR TP)"]
        M --> N{"Mode: Paper or Live?"}
        
        N -->|Paper Mode (Default)| O["LocalPaperEngine (Virtual Fills & Fee Settlement)"]
        N -->|Live Mode (--live)| P["OrderExecutionEngine (Binance REST & Dual Sweep)"]
        
        L -->|Position Already Active| Q["Check Intrabar High/Low/Close vs SL/TP"]
        Q -->|SL or TP Hit| R["Settle Realized PnL, Deduct Taker Fees & Log to CSV"]
        Q -->|Still Open| S["Hold Gate & Continue Monitoring"]
        
        O --> T["Persistent CSV Journal (trades_log.csv)"]
        P --> T
    end
```

---

## 2. Core Architectural Principles

1. **Zero-Risk Local Paper Trading by Default:**
   - Evaluates real-time price action without sending live order requests to Binance's matching engine.
   - Simulates realistic 0.05% taker fees per side (0.10% round-trip) to reflect real friction.
2. **Two-Tiered Timeframe Separation:**
   - **30m Macro Tier:** Establishes directional market bias using DMI, ADX, and EMA 9/21 crossovers across 500+ pairs.
   - **3m Micro Tier:** Identifies high-momentum Heikin-Ashi entry pivots and filters out high-frequency 1-minute noise.
3. **Dynamic Volatility Control:**
   - Stop Loss is dynamically anchored to market volatility: $\text{SL Distance} = 1.5 \times \text{ATR}_{14}(3\text{m})$.
   - Take Profit is fixed to a strict 1:3 Risk-to-Reward Ratio: $\text{TP Distance} = 3.0 \times \text{SL Distance}$.
4. **Institutional Risk Management:**
   - 80% free margin hard cap prevents margin rejections (`-2019 Margin is insufficient`).
   - Dynamic max allowable leverage queried directly from Binance (`/fapi/v1/leverageBracket`).
   - SL/TP price hierarchy sanity guard enforces exchange compliance before order submission.
5. **Anti-Orphan Dual-Endpoint Order Sweeper:**
   - Wipes both standard orders (`DELETE /fapi/v1/allOpenOrders`) and conditional trigger orders (`DELETE /fapi/v1/algoOpenOrders`).

---

## 3. Detailed Component Breakdown

```text
├── config.py              # Centralized environment & strategy parameters
├── models.py              # Data structures: StandardCandle, HACandle, Signal
├── stream_manager.py      # Async multi-symbol Binance REST & WebSocket manager
├── ha_engine.py           # Stateful Heikin-Ashi candle transformer & cache
├── regime_filter.py       # 30m Macro trend filter (ADX >= 25, +DI/-DI, EMA 9/21)
├── strategy_signal.py     # 3-Candle pivot pattern detector & 3m transition verifier
├── strategy.py            # Clean import interface for strategy routines
├── ranker.py              # Top 10 setup scoring engine (RVOL, ADX, Body/ATR)
├── risk_manager.py        # Quantitative sizing, 1.5x ATR stops, 1:3 RR math, margin caps
├── paper_engine.py        # Real-data in-memory paper trading simulation engine
├── order_execution.py     # Live Binance execution, dynamic leverage, dual cleanup
├── trade_logger.py        # Persistent CSV trade logging (trades_log.csv)
├── main.py                # Main orchestrator running macro and micro event loops
├── test_cleanup.py        # Standalone direct Binance order wiper
└── test_sltp_live.py      # Real micro-lot live dummy SL/TP diagnostic suite
```

### Module Responsibilities

#### 1. [`config.py`](file:///home/sankar/Desktop/bot/config.py)
Stores global configuration variables:
- `PAPER_TRADING`: `True` by default (enables zero-risk local simulation on live exchange feeds).
- `INTERVAL_MACRO`: `30m`
- `INTERVAL_MICRO`: `3m`
- `ADX_MIN`: `25.0`
- `ATR_PERIOD`: `14`
- `ATR_MULTIPLIER`: `1.5`
- `RR_RATIO`: `3.0` (1:3 Risk-to-Reward)
- `RISK_PERCENT`: `0.05` (5% virtual equity risk per trade)
- `VIRTUAL_INITIAL_BALANCE`: `10.0` ($10.00 USDT virtual wallet)

#### 2. [`stream_manager.py`](file:///home/sankar/Desktop/bot/stream_manager.py)
- Manages high-concurrency asynchronous HTTP requests (`aiohttp`) to fetch historical klines from Binance USD-M Futures.
- Automatically excludes stablecoins and fiat pairs (`USDCUSDT`, `FDUSDUSDT`, `TUSDUSDT`, `EURUSDT`).
- Handles rate-limiting and connection retries.

#### 3. [`ha_engine.py`](file:///home/sankar/Desktop/bot/ha_engine.py)
- Stateful computation of Heikin-Ashi bars:
  $$\text{HA\_Close} = \frac{\text{Open} + \text{High} + \text{Low} + \text{Close}}{4}$$
  $$\text{HA\_Open} = \frac{\text{Prior\_HA\_Open} + \text{Prior\_HA\_Close}}{2}$$
  $$\text{HA\_High} = \max(\text{High}, \text{HA\_Open}, \text{HA\_Close})$$
  $$\text{HA\_Low} = \min(\text{Low}, \text{HA\_Open}, \text{HA\_Close})$$
- `MultiSymbolHAEngine` routes candle streams across all pairs with ring buffers.

#### 4. [`regime_filter.py`](file:///home/sankar/Desktop/bot/regime_filter.py)
- Evaluates 30m klines to detect directional trends:
  - **BULLISH Regime:** $\text{ADX}_{14} \ge 25.0$ AND $\text{+DI}_{14} > \text{-DI}_{14}$ AND $\text{EMA}_9 \ge \text{EMA}_{21}$.
  - **BEARISH Regime:** $\text{ADX}_{14} \ge 25.0$ AND $\text{-DI}_{14} > \text{+DI}_{14}$ AND $\text{EMA}_9 \le \text{EMA}_{21}$.
  - **SIDEWAYS Regime:** Any non-trending state (discards pairs from scanning).

#### 5. [`strategy_signal.py`](file:///home/sankar/Desktop/bot/strategy_signal.py) & [`strategy.py`](file:///home/sankar/Desktop/bot/strategy.py)
- **Macro 30m Filter:** 3-Candle Reversal Pivot pattern matching the macro regime.
- **Micro 3m Trigger (`verify_3m_new_trigger`):** Requires candle 2 to be a fresh strong zero-wick Heikin-Ashi candle following an indecisive or counter-trend candle 1.
- **ATR Calculation (`calculate_atr`):** Computes Wilder's Smoothed Average True Range over 14 periods.

#### 6. [`ranker.py`](file:///home/sankar/Desktop/bot/ranker.py)
- Computes normalized composite scores (0–100) based on:
  - **Relative Volume (RVOL):** $\frac{\text{Volume}}{\text{SMA}_{20}(\text{Volume})}$ (Weight: 35%)
  - **Trend Strength (ADX):** $\min(\text{ADX} / 60, 1.0) \times 35$ (Weight: 35%)
  - **Momentum Strength (Body / ATR):** $\min(\text{Body} / (2 \times \text{ATR}), 1.0) \times 30$ (Weight: 30%)
- Selects the **Top 10** pairs and writes them to `ActiveWatchlist`.

#### 7. [`risk_manager.py`](file:///home/sankar/Desktop/bot/risk_manager.py)
- **Dynamic Sizing Math:**
  $$\text{Target Risk USD} = \text{Account Equity} \times 0.05$$
  $$\text{SL Distance} = \max(1.5 \times \text{ATR}_{14}, \text{Entry} \times 0.0015)$$
  $$\text{Quantity} = \frac{\text{Target Risk USD}}{\text{SL Distance}}$$
  $$\text{Take Profit Price} = \text{Entry} \pm (3.0 \times \text{SL Distance})$$
- **80% Free Margin Hard Cap:** If $\frac{\text{Notional}}{\text{Max Leverage}} > \text{Free Balance} \times 0.80$, scales down quantity automatically.
- **Pre-Trade Risk Verification:** Checks positive balances, valid price numbers, minimum notional ($5.00 USDT), liquidation buffers, and SL/TP direction hierarchies (`BUY: SL < Entry < TP`, `SELL: TP < Entry < SL`).

#### 8. [`paper_engine.py`](file:///home/sankar/Desktop/bot/paper_engine.py)
- `LocalPaperEngine` tracks virtual balance and position state in memory.
- Fills entries at real live prices from Binance.
- Evaluates High/Low/Close ticks bar-by-bar to trigger `TP_HIT` or `SL_HIT`.
- Deducts simulated taker fees (0.05% entry + 0.05% exit = 0.10% total).
- Writes trade statistics to `trades_log.csv`.

#### 9. [`order_execution.py`](file:///home/sankar/Desktop/bot/order_execution.py)
- For live trading (`--live`): Queries dynamic leverage brackets from `/fapi/v1/leverageBracket`.
- Places atomic `MARKET` entry, `STOP_MARKET` (SL), and `TAKE_PROFIT_MARKET` (TP) bracket orders.
- Background anti-orphan monitor uses multi-check verification (2 consecutive checks) to prevent false-positive order wiping during API glitches.
- Direct dual-endpoint hard cleaner sweeps `/fapi/v1/allOpenOrders` and `/fapi/v1/algoOpenOrders`.

---

## 4. State Machine & Trade Lifecycle

```mermaid
stateDiagram-v2
    [*] --> IdleScanner
    IdleScanner --> MacroScanning: Every 30m
    MacroScanning --> WatchlistUpdated: Top 10 Ranked Pairs
    WatchlistUpdated --> MicroScanning: Every 3m
    
    state MicroScanning {
        [*] --> CheckTradeGate
        CheckTradeGate --> EvaluatingSignals: Gate Open (No Active Trade)
        CheckTradeGate --> MonitorActivePosition: Gate Locked (Trade Active)
        
        EvaluatingSignals --> RiskValidation: 3m HA Trigger Found
        RiskValidation --> OrderExecution: Validation Passed
        RiskValidation --> [*]: Validation Failed
        
        OrderExecution --> TradeLocked: Fill Confirmed
        TradeLocked --> MonitorActivePosition
        
        MonitorActivePosition --> PositionClosed: SL or TP Reached
        PositionClosed --> OrderCleanup: Multi-Check Confirmed
        OrderCleanup --> GateReleased: Bracket Orders Wiped
        GateReleased --> [*]
    }
```

---

## 5. Execution Modes & Command Reference

### Local Paper Trading (Zero Real Money Risk)
```bash
# Run continuous paper trading against live Binance feeds
python3 main.py

# Run a single macro scan + micro evaluation pass
python3 main.py --once
```

### Real-Money Live Trading (Binance Futures)
```bash
# Run live with real orders on Binance
python3 main.py --live

# Run single pass live
python3 main.py --live --once
```

### Diagnostic & Verification Suite
```bash
# Test micro-lot bracket order placement and dual cleanup on Binance
python3 test_sltp_live.py --symbol DOGEUSDT --leverage 20

# Force-wipe all open and conditional algo orders for a symbol
python3 test_cleanup.py --symbol DOGEUSDT

# Run complete automated unit test suite (48 tests)
pytest -v
```

---

## 6. Risk Safety & Error Prevention Summary

| Risk / Failure Mode | Root Cause | Engineering Solution |
| :--- | :--- | :--- |
| **API Latency False Closes** | Empty snapshot or `contracts: 0` during ledger update | Multi-check verification (`verify_position_really_closed` with 2 consecutive checks). |
| **Orphaned SL/TP Orders** | CCXT `cancel_all_orders` misses conditional triggers | Dual-sweep cleanup targeting both `/allOpenOrders` and `/algoOpenOrders`. |
| **Naked Active Positions** | Order wipes occurring while trade is open | `check_and_protect_active_positions` detects open positions with 0 orders and re-attaches brackets. |
| **Insufficient Margin (`-2019`)** | Position notional requiring more margin than free equity | 80% free margin hard cap automatically scales down position quantity. |
| **ReduceOnly Rejections (`-2022`)** | Emergency rollback firing market closes when entry failed | Safe rollback guard checks `contracts > 0` before firing `reduceOnly` close orders. |
| **1m Market-Maker Noise** | High false-positive transitions on 1m bars | Upgraded to **30m Macro / 3m Micro timeframe stack** with **1.5x ATR stops**. |
