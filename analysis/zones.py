from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class Zone:
    kind: str
    direction: Literal["bullish", "bearish", "neutral"]
    low: float
    high: float
    created_at: object
    source_index: int
    score: int
    grade: str
    fresh: bool
    status: str = "Fresh"


def _grade(score: int) -> str:
    if score >= 90:
        return "S"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 60:
        return "C"
    return "D"


def detect_fvg_zones(df: pd.DataFrame, lookback: int = 120, atr_column: str = "ATR") -> list[Zone]:
    """Detect three-candle fair-value gaps. This is a mechanical candidate, not a trade signal."""
    required = {"High", "Low", "Close"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must contain {sorted(required)}")
    start = max(2, len(df) - lookback)
    zones: list[Zone] = []
    for i in range(start, len(df)):
        prev_high = float(df["High"].iloc[i - 2])
        prev_low = float(df["Low"].iloc[i - 2])
        current_low = float(df["Low"].iloc[i])
        current_high = float(df["High"].iloc[i])
        atr = float(df[atr_column].iloc[i]) if atr_column in df.columns and pd.notna(df[atr_column].iloc[i]) else None

        if current_low > prev_high:
            low, high, direction = prev_high, current_low, "bullish"
        elif current_high < prev_low:
            low, high, direction = current_high, prev_low, "bearish"
        else:
            continue

        gap = high - low
        size_score = 15 if atr and gap >= atr * 0.25 else 8 if gap > 0 else 0
        # Base score only: trend, liquidity and confluence are added by the full engine later.
        score = min(100, 45 + size_score)
        touched = False
        mitigated = False
        for j in range(i + 1, len(df)):
            candle_low = float(df["Low"].iloc[j])
            candle_high = float(df["High"].iloc[j])
            if candle_low <= high and candle_high >= low:
                touched = True
            if direction == "bullish" and candle_low <= low:
                mitigated = True
            elif direction == "bearish" and candle_high >= high:
                mitigated = True
        status = "Mitigated" if mitigated else "Touched" if touched else "Fresh"
        zones.append(Zone("FVG", direction, low, high, df.index[i], i, score, _grade(score),
                          status == "Fresh", status))
    return zones


def detect_order_block_candidates(df: pd.DataFrame, lookback: int = 80, displacement_atr: float = 1.0,
                                  atr_column: str = "ATR") -> list[Zone]:
    """Find the last opposite candle before a large directional candle; heuristic candidate only."""
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must contain {sorted(required)}")
    start = max(1, len(df) - lookback)
    zones: list[Zone] = []
    for i in range(start, len(df)):
        atr = float(df[atr_column].iloc[i]) if atr_column in df.columns and pd.notna(df[atr_column].iloc[i]) else None
        if not atr or atr <= 0:
            continue
        body = float(df["Close"].iloc[i]) - float(df["Open"].iloc[i])
        if abs(body) < atr * displacement_atr:
            continue
        direction = "bullish" if body > 0 else "bearish"
        previous_body = float(df["Close"].iloc[i - 1]) - float(df["Open"].iloc[i - 1])
        is_opposite = previous_body < 0 if direction == "bullish" else previous_body > 0
        if not is_opposite:
            continue
        low = float(df["Low"].iloc[i - 1])
        high = float(df["High"].iloc[i - 1])
        touched = any(float(df["Low"].iloc[j]) <= high and float(df["High"].iloc[j]) >= low for j in range(i + 1, len(df)))
        score = 50 + (15 if abs(body) >= atr * 1.5 else 5)
        zones.append(Zone("OB candidate", direction, low, high, df.index[i - 1], i - 1, score,
                          _grade(score), not touched, "Fresh" if not touched else "Touched"))
    return zones


def score_zone(zone: Zone, trend_bias: str = "neutral", has_liquidity_sweep: bool = False,
               has_structure_break: bool = False, confluence_count: int = 0) -> dict:
    """Transparent preliminary zone score; correlated evidence must not be double-counted."""
    score = 45
    reasons = ["คะแนนพื้นฐานของรูปแบบโซน"]
    if zone.fresh:
        score += 15
        reasons.append("โซนยังไม่ถูกกลับมาทดสอบ")
    else:
        score -= 10
        reasons.append("โซนถูกแตะแล้ว")
    if trend_bias == zone.direction:
        score += 15
        reasons.append("สอดคล้องกับแนวโน้มหลัก")
    elif trend_bias in {"bullish", "bearish"}:
        score -= 10
        reasons.append("สวนแนวโน้มหลัก")
    if has_liquidity_sweep:
        score += 10
        reasons.append("มีหลักฐาน Liquidity Sweep")
    if has_structure_break:
        score += 10
        reasons.append("มีหลักฐาน Structure Break")
    # Cap confluence so overlapping labels cannot dominate the score.
    score += min(max(confluence_count, 0), 2) * 5
    if confluence_count:
        reasons.append("มีโซนหรือหลักฐานประกอบ")
    score = max(0, min(100, score))
    return {"score": score, "grade": _grade(score), "reasons": reasons,
            "is_trade_signal": False}


def detect_supply_demand_zones(
    df: pd.DataFrame,
    lookback: int = 160,
    swing_window: int = 3,
    atr_column: str = "ATR",
) -> list[Zone]:
    """Create supply/demand candidates around confirmed pivot candles.

    Zone boundaries use the pivot candle's full range. These are analytical
    candidates, not proof of institutional orders or automatic trade signals.
    """
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must contain {sorted(required)}")
    if swing_window < 1 or lookback < 1:
        raise ValueError("swing_window and lookback must be positive")
    start = max(swing_window, len(df) - lookback)
    end = len(df) - swing_window
    zones: list[Zone] = []
    for i in range(start, end):
        high = float(df["High"].iloc[i])
        low = float(df["Low"].iloc[i])
        left_high = df["High"].iloc[i-swing_window:i]
        right_high = df["High"].iloc[i+1:i+swing_window+1]
        left_low = df["Low"].iloc[i-swing_window:i]
        right_low = df["Low"].iloc[i+1:i+swing_window+1]
        is_supply = high > float(left_high.max()) and high >= float(right_high.max())
        is_demand = low < float(left_low.min()) and low <= float(right_low.min())
        if not (is_supply or is_demand):
            continue
        direction = "bearish" if is_supply else "bullish"
        touched = False
        invalidated = False
        for j in range(i + 1, len(df)):
            future_low = float(df["Low"].iloc[j])
            future_high = float(df["High"].iloc[j])
            if future_low <= high and future_high >= low:
                touched = True
            if direction == "bullish" and future_low < low:
                invalidated = True
            elif direction == "bearish" and future_high > high:
                invalidated = True
        status = "Invalidated" if invalidated else "Touched" if touched else "Fresh"
        atr = float(df[atr_column].iloc[i]) if atr_column in df.columns and pd.notna(df[atr_column].iloc[i]) else 0.0
        score = min(70, 50 + (10 if atr > 0 and (high - low) >= atr * 0.5 else 0))
        zones.append(Zone("Supply" if is_supply else "Demand", direction, low, high,
                          df.index[i], i, score, _grade(score), status == "Fresh", status))
    return zones
