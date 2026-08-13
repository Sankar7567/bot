"""
Unit tests for Module: ranker.py
"""

import pytest
from models import HACandle
from ranker import RankerEngine, SignalCandidate


def test_ranker_composite_scoring():
    engine = RankerEngine()
    score = engine.calculate_composite_score(rvol=3.0, adx=60.0, body_to_atr_ratio=2.0)
    # rvol_score = 35, adx_score = 35, atr_score = 30 -> Total 100.0
    assert score == 100.0


def test_ranker_sorting_top_10():
    engine = RankerEngine()
    c1 = HACandle("BTC", 1000, 100, 105, 95, 102, 10)
    c2 = HACandle("BTC", 2000, 102, 110, 102, 108, 15)

    candidates = [
        SignalCandidate("LOW", "BUY", rvol=1.0, adx=25.0, body_to_atr_ratio=0.5, composite_score=30.0, candle_1=c1, candle_2=c2, timestamp=2000),
        SignalCandidate("HIGH", "BUY", rvol=3.0, adx=50.0, body_to_atr_ratio=1.8, composite_score=90.0, candle_1=c1, candle_2=c2, timestamp=2000),
        SignalCandidate("MID", "SELL", rvol=2.0, adx=35.0, body_to_atr_ratio=1.0, composite_score=60.0, candle_1=c1, candle_2=c2, timestamp=2000),
    ]

    top = engine.rank_candidates(candidates, top_n=2)

    assert len(top) == 2
    assert top[0].symbol == "HIGH"
    assert top[1].symbol == "MID"
