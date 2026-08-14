"""
Module: Strategy & Signal Interface (strategy.py)

Exports strategy signal detectors, ATR calculation, and Heikin-Ashi transition triggers.
"""

from strategy_signal import (
    StrategySignalDetector,
    calculate_atr,
    verify_3m_new_trigger,
    verify_1m_new_trigger,
    verify_ha_transition_trigger,
    verify_1m_confirmation,
)

__all__ = [
    "StrategySignalDetector",
    "calculate_atr",
    "verify_3m_new_trigger",
    "verify_1m_new_trigger",
    "verify_ha_transition_trigger",
    "verify_1m_confirmation",
]
