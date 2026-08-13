"""
Module: Top 10 Candidate Ranker Engine (ranker.py)

Scores and ranks signal candidates to select the top 10 strongest setups based on a weighted
composite score combining Relative Volume (RVOL), ADX Trend Strength, and Candle Body to ATR Ratio.
"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Literal, Optional
from models import HACandle


@dataclass
class SignalCandidate:
    """Represents a validated trading signal candidate with scoring metrics."""
    symbol: str
    signal_type: Literal["BUY", "SELL"]
    rvol: float  # Relative Volume = Candle 3 Volume / 20-period SMA Volume
    adx: float  # Average Directional Index (14)
    body_to_atr_ratio: float  # Candle 3 Body Size / ATR 14
    composite_score: float
    candle_1: HACandle
    candle_2: HACandle
    candle_3: Optional[HACandle] = None
    timestamp: int = 0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.candle_1:
            d["candle_1"] = self.candle_1.to_dict()
        if self.candle_2:
            d["candle_2"] = self.candle_2.to_dict()
        if self.candle_3:
            d["candle_3"] = self.candle_3.to_dict()
        return d


class RankerEngine:
    """
    Decoupled scoring and ranking engine for selecting the Top 10 signal candidates.
    """

    @staticmethod
    def calculate_composite_score(
        rvol: float, adx: float, body_to_atr_ratio: float
    ) -> float:
        """
        Calculate weighted normalized composite score (0-100 scale):
        - rvol_score = Min(rvol / 3.0, 1.0) * 35  (Weight: 35%)
        - adx_score  = Min(adx / 60.0, 1.0) * 35   (Weight: 35%)
        - atr_score  = Min(body_to_atr_ratio / 2.0, 1.0) * 30 (Weight: 30%)
        """
        rvol_score = min(max(rvol, 0.0) / 3.0, 1.0) * 35.0
        adx_score = min(max(adx, 0.0) / 60.0, 1.0) * 35.0
        atr_score = min(max(body_to_atr_ratio, 0.0) / 2.0, 1.0) * 30.0

        composite_score = rvol_score + adx_score + atr_score
        return round(composite_score, 1)

    def rank_candidates(
        self, candidates: List[SignalCandidate], top_n: int = 10
    ) -> List[SignalCandidate]:
        """
        Sort candidates by composite_score in descending order and return top_n candidates.
        """
        sorted_candidates = sorted(
            candidates, key=lambda c: c.composite_score, reverse=True
        )
        return sorted_candidates[:top_n]
