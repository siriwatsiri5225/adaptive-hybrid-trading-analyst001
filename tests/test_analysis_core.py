import pandas as pd

from analysis.market_structure import classify_structure, detect_swings
from analysis.zones import detect_fvg_zones, score_zone, Zone


def test_detect_fvg_and_zone_score():
    df = pd.DataFrame({
        "Open": [10, 11, 13, 14, 15],
        "High": [11, 12, 14, 15, 16],
        "Low": [9, 10, 13, 14, 15],
        "Close": [10.5, 11.5, 13.5, 14.5, 15.5],
        "ATR": [1, 1, 1, 1, 1],
    })
    zones = detect_fvg_zones(df)
    assert zones
    result = score_zone(zones[0], trend_bias="bullish", has_liquidity_sweep=True)
    assert 0 <= result["score"] <= 100
    assert result["is_trade_signal"] is False


def test_structure_classification():
    df = pd.DataFrame({"High": [2, 4, 3, 5, 4, 6, 5], "Low": [1, 2, 1.5, 3, 2.5, 4, 3.5]})
    highs, lows = detect_swings(df, left=1, right=1)
    result = classify_structure(highs, lows)
    assert result["bias"] in {"bullish", "bearish", "bullish_weak", "bearish_weak", "neutral"}


def test_zone_score_never_exceeds_100():
    zone = Zone("FVG", "bullish", 100, 101, 1, 2, 50, "D", True)
    result = score_zone(zone, "bullish", True, True, 10)
    assert result["score"] == 100
