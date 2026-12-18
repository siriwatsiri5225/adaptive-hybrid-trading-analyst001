import pandas as pd
import pytest

from analysis.market_structure import (
    Swing,
    classify_structure,
    detect_latest_liquidity_sweep,
    detect_latest_structure_event,
    detect_liquidity_pools,
    detect_swings,
)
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



def test_structure_event_only_fires_on_fresh_close_cross():
    highs = [Swing(2, 2, 12.0, "high")]
    lows = []
    already_above = pd.DataFrame({"Close": [11.5, 11.8, 12.1, 12.2, 12.5]})
    assert detect_latest_structure_event(already_above, highs, lows, "bullish") is None

    crossing = pd.DataFrame({"Close": [11.0, 11.4, 11.6, 11.8, 12.2]})
    event = detect_latest_structure_event(crossing, highs, lows, "bearish")
    assert event is not None
    assert event.kind == "CHoCH"
    assert event.direction == "bullish"
    assert event.level == 12.0


def test_equal_high_liquidity_pool_detection():
    swings = [
        Swing(2, 2, 100.0, "high"),
        Swing(5, 5, 100.15, "high"),
        Swing(8, 8, 103.0, "high"),
    ]
    pools = detect_liquidity_pools(swings, "high", tolerance=0.2)
    assert len(pools) == 1
    assert pools[0].kind == "buy-side"
    assert pools[0].touches == 2
    assert pools[0].level == pytest.approx(100.075)


def test_latest_liquidity_sweep_requires_wick_and_close_back_inside():
    highs = [Swing(2, 2, 100.0, "high")]
    lows = [Swing(3, 3, 90.0, "low")]
    swept = pd.DataFrame({
        "High": [97.0, 98.0, 99.0, 99.0, 101.0], "Low": [95.0, 94.0, 93.0, 94.0, 94.0], "Close": [96.0, 97.0, 98.0, 98.0, 99.0],
    })
    event = detect_latest_liquidity_sweep(swept, highs, lows)
    assert event is not None
    assert event.kind == "buy-side sweep"
    assert event.level == 100.0

    no_reclaim = swept.copy()
    no_reclaim.loc[4, "Close"] = 100.5
    assert detect_latest_liquidity_sweep(no_reclaim, highs, lows) is None
