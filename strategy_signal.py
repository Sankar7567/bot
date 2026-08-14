"""
Module 3: Signal & Pattern Detector (strategy_signal.py)

Evaluates:
1. 3-Candle Pattern Transition Sequence (30m Macro Scan)
2. 3m Live Micro NEW Strong Transition Entry (3m Micro Scan)
3. Dynamic ATR(14) Volatility Calculation
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union

from models import StandardCandle, HACandle, Signal
from ha_engine import HACalculator

logger = logging.getLogger(__name__)


def calculate_atr(candles: List[Any], period: int = 14) -> float:
    """
    Calculates current ATR(14) across a sequence of standard candles using Wilder's smoothing.
    """
    if len(candles) < period + 1:
        return 0.0

    highs = []
    lows = []
    closes = []

    for c in candles:
        if hasattr(c, "high") and hasattr(c, "low") and hasattr(c, "close"):
            highs.append(float(c.high))
            lows.append(float(c.low))
            closes.append(float(c.close))
        elif isinstance(c, dict):
            highs.append(float(c.get("high", c.get("h", 0))))
            lows.append(float(c.get("low", c.get("l", 0))))
            closes.append(float(c.get("close", c.get("c", 0))))
        elif isinstance(c, (list, tuple)) and len(c) >= 5:
            highs.append(float(c[2]))
            lows.append(float(c[3]))
            closes.append(float(c[4]))

    highs_arr = np.array(highs, dtype=np.float64)
    lows_arr = np.array(lows, dtype=np.float64)
    closes_arr = np.array(closes, dtype=np.float64)

    if len(closes_arr) <= period:
        return 0.0

    tr1 = highs_arr[1:] - lows_arr[1:]
    tr2 = np.abs(highs_arr[1:] - closes_arr[:-1])
    tr3 = np.abs(lows_arr[1:] - closes_arr[:-1])
    tr = np.maximum(tr1, np.maximum(tr2, tr3))

    if len(tr) < period:
        return 0.0

    atr = np.mean(tr[:period])
    for i in range(period, len(tr)):
        atr = (atr * (period - 1) + tr[i]) / period

    return float(atr)


def verify_3m_new_trigger(
    ha_candle_1: HACandle,
    ha_candle_2: HACandle,
    direction: str,
    tolerance: float = 0.0001,
    doji_threshold: float = 0.15,
) -> bool:
    """
    Verify 3m NEW Strong HA Transition Entry.
    
    1. BUY ENTRY (30m Bias == "BUY"):
       - candle_2 (latest closed 3m) MUST be STRONG GREEN (close > open & zero lower wick).
       - candle_1 (previous closed 3m) MUST NOT BE STRONG GREEN (was red, had lower wick, or doji).
       - If candle_1 was ALREADY Strong Green, returns False (prevents late entries).
       
    2. SELL ENTRY (30m Bias == "SELL"):
       - candle_2 (latest closed 3m) MUST be STRONG RED (close < open & zero upper wick).
       - candle_1 (previous closed 3m) MUST NOT BE STRONG RED (was green, had upper wick, or doji).
       - If candle_1 was ALREADY Strong Red, returns False (prevents late entries).
    """
    def _is_doji(c: HACandle) -> bool:
        rng = c.high - c.low
        if rng <= 1e-8:
            return True
        return (abs(c.close - c.open) / rng) <= doji_threshold

    def _is_strong_green(c: HACandle) -> bool:
        if c.close <= c.open or _is_doji(c):
            return False
        lower_wick = c.open - c.low
        return lower_wick <= (c.open * tolerance) + 1e-8

    def _is_strong_red(c: HACandle) -> bool:
        if c.close >= c.open or _is_doji(c):
            return False
        upper_wick = c.high - c.open
        return upper_wick <= (c.open * tolerance) + 1e-8

    c1_strong_green = _is_strong_green(ha_candle_1)
    c1_strong_red = _is_strong_red(ha_candle_1)

    c2_strong_green = _is_strong_green(ha_candle_2)
    c2_strong_red = _is_strong_red(ha_candle_2)

    if direction == "BUY":
        return c2_strong_green and not c1_strong_green

    if direction == "SELL":
        return c2_strong_red and not c1_strong_red

    return False


# Backward compatibility aliases
verify_1m_new_trigger = verify_3m_new_trigger
verify_ha_transition_trigger = verify_3m_new_trigger


def verify_1m_confirmation(ha_candle: HACandle, direction: str, tolerance: float = 0.0001) -> bool:
    """Legacy single-candle fallback helper."""
    if direction == "BUY":
        if ha_candle.close <= ha_candle.open:
            return False
        return (ha_candle.open - ha_candle.low) <= (ha_candle.open * tolerance) + 1e-8
    elif direction == "SELL":
        if ha_candle.close >= ha_candle.open:
            return False
        return (ha_candle.high - ha_candle.open) <= (ha_candle.open * tolerance) + 1e-8
    return False


class StrategySignalDetector:
    """
    Quantitative 3-Candle Pattern Transition & Micro NEW Transition Entry Detector.
    """

    def __init__(self, wick_tolerance: float = 0.01, doji_threshold: float = 0.15):
        self.wick_tolerance = wick_tolerance
        self.doji_threshold = doji_threshold

    def is_doji(self, candle: HACandle) -> bool:
        """Check if candle is Doji / Indecisive."""
        candle_range = candle.high - candle.low
        if candle_range <= 1e-8:
            return True
        body = abs(candle.close - candle.open)
        return (body / candle_range) <= self.doji_threshold

    def is_strong_green(self, candle: HACandle, tolerance: Optional[float] = None) -> bool:
        """Strong Green HA Candle (Close > Open and zero lower wick)."""
        tol = tolerance if tolerance is not None else self.wick_tolerance
        if candle.close <= candle.open:
            return False
        if self.is_doji(candle):
            return False
        body_length = candle.close - candle.open
        lower_wick = candle.open - candle.low
        return lower_wick <= (body_length * tol) + 1e-8

    def is_strong_red(self, candle: HACandle, tolerance: Optional[float] = None) -> bool:
        """Strong Red HA Candle (Close < Open and zero upper wick)."""
        tol = tolerance if tolerance is not None else self.wick_tolerance
        if candle.close >= candle.open:
            return False
        if self.is_doji(candle):
            return False
        body_length = candle.open - candle.close
        upper_wick = candle.high - candle.open
        return upper_wick <= (body_length * tol) + 1e-8

    # Backward compatibility aliases
    def is_strong_bullish(self, candle: HACandle, tolerance: Optional[float] = None) -> bool:
        return self.is_strong_green(candle, tolerance)

    def is_strong_bearish(self, candle: HACandle, tolerance: Optional[float] = None) -> bool:
        return self.is_strong_red(candle, tolerance)

    def evaluate_3m_trigger(
        self, ha_candle_1: HACandle, ha_candle_2: HACandle, direction: str, tolerance: float = 0.0001
    ) -> bool:
        """Helper to verify 3m NEW HA transition entry."""
        return verify_3m_new_trigger(ha_candle_1, ha_candle_2, direction, tolerance, self.doji_threshold)

    def evaluate_1m_trigger(
        self, ha_candle_1: HACandle, ha_candle_2: HACandle, direction: str, tolerance: float = 0.0001
    ) -> bool:
        """Alias for 1m transition trigger."""
        return verify_3m_new_trigger(ha_candle_1, ha_candle_2, direction, tolerance, self.doji_threshold)

    def evaluate_3candle_signal(
        self, candle_1: HACandle, candle_2: HACandle, candle_3: HACandle, regime: str
    ) -> str:
        """
        Evaluates 3-Candle Pattern Transition Sequence:
        
        SELL Signal Sequence (ALL MUST BE TRUE):
        1. regime == "BEARISH"
        2. Candle 1 MUST be GREEN (close > open)
        3. Candle 2 MUST be RED (close < open) AND NOT Strong Red (has upper wick or doji)
        4. Candle 3 MUST be STRONG RED (close < open & zero upper wick)
        
        BUY Signal Sequence (ALL MUST BE TRUE):
        1. regime == "BULLISH"
        2. Candle 1 MUST be RED (close < open)
        3. Candle 2 MUST be GREEN (close > open) AND NOT Strong Green (has lower wick or doji)
        4. Candle 3 MUST be STRONG GREEN (close > open & zero lower wick)
        """
        if regime not in ("BULLISH", "BEARISH"):
            return "NONE"

        tol = self.wick_tolerance

        c1_green = candle_1.close > candle_1.open
        c1_red = candle_1.close < candle_1.open

        c2_green = candle_2.close > candle_2.open
        c2_red = candle_2.close < candle_2.open
        c2_strong_green = self.is_strong_green(candle_2, tol)
        c2_strong_red = self.is_strong_red(candle_2, tol)

        c3_strong_green = self.is_strong_green(candle_3, tol)
        c3_strong_red = self.is_strong_red(candle_3, tol)

        # BUY Sequence: BULLISH regime + Candle 1 Red + Candle 2 Non-Strong Green + Candle 3 Strong Green
        if regime == "BULLISH" and c1_red and c2_green and (not c2_strong_green) and c3_strong_green:
            return "BUY"

        # SELL Sequence: BEARISH regime + Candle 1 Green + Candle 2 Non-Strong Red + Candle 3 Strong Red
        if regime == "BEARISH" and c1_green and c2_red and (not c2_strong_red) and c3_strong_red:
            return "SELL"

        return "NONE"

    def evaluate_signal(self, candle_1: HACandle, candle_2: HACandle, regime: str) -> str:
        """Fallback 2-candle evaluator for legacy callers."""
        if regime == "BULLISH" and self.is_strong_green(candle_2) and not self.is_strong_green(candle_1):
            return "BUY"
        if regime == "BEARISH" and self.is_strong_red(candle_2) and not self.is_strong_red(candle_1):
            return "SELL"
        return "NONE"

    def detect_signal(
        self,
        candles_input: Union[List[StandardCandle], List[HACandle], Tuple[HACandle, HACandle, HACandle]],
        ha_candles: Optional[List[HACandle]] = None,
        wick_tolerance: Optional[float] = None,
        regime: Optional[str] = "BULLISH",
    ) -> Signal:
        """
        Evaluate candle sequence for 3-Candle Pattern Transition.
        """
        if wick_tolerance is not None:
            self.wick_tolerance = wick_tolerance

        if isinstance(candles_input, (tuple, list)) and len(candles_input) == 3 and isinstance(candles_input[0], HACandle):
            c1, c2, c3 = candles_input[0], candles_input[1], candles_input[2]
        elif isinstance(candles_input, list) and candles_input and isinstance(candles_input[0], HACandle):
            ha_candles_list = candles_input
            if len(ha_candles_list) < 3:
                symbol = ha_candles_list[0].symbol
                fallback_c = ha_candles_list[-1]
                return Signal(symbol, "NONE", fallback_c, fallback_c, fallback_c, fallback_c.timestamp, reason="Need at least 3 HA candles.")
            c1, c2, c3 = ha_candles_list[-3], ha_candles_list[-2], ha_candles_list[-1]
        elif isinstance(candles_input, list) and candles_input and isinstance(candles_input[0], StandardCandle):
            std_candles = candles_input
            if not ha_candles:
                calc = HACalculator(max_history=len(std_candles))
                ha_candles_list = calc.process_sequence(std_candles)
            else:
                ha_candles_list = ha_candles
            if len(ha_candles_list) < 3:
                symbol = std_candles[0].symbol
                fallback_c = ha_candles_list[-1] if ha_candles_list else HACandle(symbol, 0, 0, 0, 0, 0, 0)
                return Signal(symbol, "NONE", fallback_c, fallback_c, fallback_c, fallback_c.timestamp, reason="Need at least 3 HA candles.")
            c1, c2, c3 = ha_candles_list[-3], ha_candles_list[-2], ha_candles_list[-1]
        else:
            symbol = candles_input[0].symbol if (isinstance(candles_input, list) and candles_input) else "UNKNOWN"
            fallback_c = HACandle(symbol, 0, 0, 0, 0, 0, 0)
            return Signal(symbol, "NONE", fallback_c, fallback_c, fallback_c, 0, reason="Invalid candle inputs.")

        symbol = c3.symbol
        active_regime = regime or "BULLISH"
        signal_result = self.evaluate_3candle_signal(c1, c2, c3, regime=active_regime)

        if signal_result == "BUY":
            reason = (
                f"BUY Signal [{symbol}]: 3-Candle Reversal Pivot (Candle 1 Red -> Candle 2 Weak Green -> Candle 3 Strong Green Trigger) in BULLISH Regime."
            )
            return Signal(symbol=symbol, signal_type="BUY", candle_1=c1, candle_2=c2, candle_3=c3, timestamp=c3.timestamp, reason=reason)

        if signal_result == "SELL":
            reason = (
                f"SELL Signal [{symbol}]: 3-Candle Reversal Pivot (Candle 1 Green -> Candle 2 Weak Red -> Candle 3 Strong Red Trigger) in BEARISH Regime."
            )
            return Signal(symbol=symbol, signal_type="SELL", candle_1=c1, candle_2=c2, candle_3=c3, timestamp=c3.timestamp, reason=reason)

        return Signal(symbol=symbol, signal_type="NONE", candle_1=c1, candle_2=c2, candle_3=c3, timestamp=c3.timestamp, reason="No 3-candle reversal pattern matching regime.")
