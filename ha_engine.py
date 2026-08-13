"""
Module 2: Heikin-Ashi Calculation Core & Multi-Symbol Engine (ha_engine.py)

Processes standard OHLCV candles into Heikin-Ashi (HA) candles across multiple symbols.
Maintains a state map of Dict[str, HACalculator] for rolling HA candle history per symbol.
"""

from collections import deque
from typing import List, Dict, Tuple, Optional

from models import StandardCandle, HACandle


class HACalculator:
    """
    Manages Heikin-Ashi state for a single symbol.
    """

    def __init__(self, max_history: int = 100):
        self.max_history = max(50, max_history)
        self._ha_buffer: deque[HACandle] = deque(maxlen=self.max_history)

    @property
    def ha_buffer(self) -> List[HACandle]:
        """Return a snapshot list of current rolling HA candles."""
        return list(self._ha_buffer)

    def clear(self) -> None:
        """Clear the internal HA candle buffer."""
        self._ha_buffer.clear()

    @staticmethod
    def calculate_ha_candle(candle: StandardCandle, prev_ha: Optional[HACandle] = None) -> HACandle:
        """
        Calculate a single Heikin-Ashi candle state given a StandardCandle and optional previous HACandle.
        
        Formulas:
        - HA_Close = (Open + High + Low + Close) / 4
        - HA_Open = (Previous HA_Open + Previous HA_Close) / 2
          (Edge case: First candle seeds HA_Open = (Standard_Open + Standard_Close) / 2)
        - HA_High = Max(High, HA_Open, HA_Close)
        - HA_Low = Min(Low, HA_Open, HA_Close)
        """
        ha_close = (candle.open + candle.high + candle.low + candle.close) / 4.0

        if prev_ha is None:
            ha_open = (candle.open + candle.close) / 2.0
        else:
            ha_open = (prev_ha.open + prev_ha.close) / 2.0

        ha_high = max(candle.high, ha_open, ha_close)
        ha_low = min(candle.low, ha_open, ha_close)

        return HACandle(
            symbol=candle.symbol,
            timestamp=candle.timestamp,
            open=ha_open,
            high=ha_high,
            low=ha_low,
            close=ha_close,
            volume=candle.volume,
        )

    def process_candle(self, candle: StandardCandle) -> HACandle:
        """Process a single candle and append to internal rolling array."""
        prev_ha = self._ha_buffer[-1] if self._ha_buffer else None
        ha_candle = self.calculate_ha_candle(candle, prev_ha)
        self._ha_buffer.append(ha_candle)
        return ha_candle

    def process_sequence(self, candles: List[StandardCandle]) -> List[HACandle]:
        """Process a sequence of candles sequentially."""
        processed: List[HACandle] = []
        for candle in candles:
            ha = self.process_candle(candle)
            processed.append(ha)
        return processed


class MultiSymbolHAEngine:
    """
    Rolling state manager for Heikin-Ashi calculations across MULTIPLE trading symbols.
    Maintains a dictionary mapping symbol strings to individual HACalculator instances.
    """

    def __init__(self, max_history_per_symbol: int = 100):
        self.max_history_per_symbol = max_history_per_symbol
        self.calculators: Dict[str, HACalculator] = {}

    def get_calculator(self, symbol: str) -> HACalculator:
        """Get or initialize the HACalculator instance for a given symbol."""
        sym = symbol.upper()
        if sym not in self.calculators:
            self.calculators[sym] = HACalculator(max_history=self.max_history_per_symbol)
        return self.calculators[sym]

    def seed_symbol_history(self, symbol: str, candles: List[StandardCandle]) -> List[HACandle]:
        """
        Pre-fill each symbol's initial historical HA candles on startup.
        """
        calc = self.get_calculator(symbol)
        calc.clear()
        return calc.process_sequence(candles)

    def process_closed_candle(self, candle: StandardCandle) -> Optional[Tuple[HACandle, HACandle]]:
        """
        Route the incoming closed candle to the correct symbol's calculator.
        Returns the latest 2 completed HA candles (Candle 1 and Candle 2) for that symbol.
        If fewer than 2 candles exist, returns None.
        """
        calc = self.get_calculator(candle.symbol)
        calc.process_candle(candle)

        history = calc.ha_buffer
        if len(history) < 2:
            return None

        return history[-2], history[-1]
