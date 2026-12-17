from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class Swing:
    index: int
    timestamp: object
    price: float
    kind: Literal["high", "low"]


@dataclass(frozen=True)
class StructureEvent:
    kind: str
    direction: Literal["bullish", "bearish"]
    level: float
    timestamp: object
    confirmed: bool


def detect_swings(df: pd.DataFrame, left: int = 3, right: int = 3) -> tuple[list[Swing], list[Swing]]:
    """Return confirmed pivot highs/lows; right bars are required for confirmation."""
    required = {"High", "Low"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must contain {sorted(required)}")
    if left < 1 or right < 1:
        raise ValueError("left and right must be positive integers")

    highs: list[Swing] = []
    lows: list[Swing] = []
    high_values = df["High"].astype(float).reset_index(drop=True)
    low_values = df["Low"].astype(float).reset_index(drop=True)

    for i in range(left, len(df) - right):
        high_window = high_values.iloc[i-left:i+right+1]
        low_window = low_values.iloc[i-left:i+right+1]
        high = float(high_values.iloc[i])
        low = float(low_values.iloc[i])
        # Strict comparison on at least one side avoids marking every equal high/low as a pivot.
        if high == float(high_window.max()) and high > float(high_values.iloc[i-left:i].max()) and high >= float(high_values.iloc[i+1:i+right+1].max()):
            highs.append(Swing(i, df.index[i], high, "high"))
        if low == float(low_window.min()) and low < float(low_values.iloc[i-left:i].min()) and low <= float(low_values.iloc[i+1:i+right+1].min()):
            lows.append(Swing(i, df.index[i], low, "low"))
    return highs, lows


def classify_structure(highs: list[Swing], lows: list[Swing]) -> dict:
    """Classify broad swing sequence using the two latest confirmed highs and lows."""
    result = {"bias": "neutral", "label": "ยังไม่มีโครงสร้างชัดเจน", "higher_high": False,
              "higher_low": False, "lower_high": False, "lower_low": False}
    if len(highs) >= 2:
        result["higher_high"] = highs[-1].price > highs[-2].price
        result["lower_high"] = highs[-1].price < highs[-2].price
    if len(lows) >= 2:
        result["higher_low"] = lows[-1].price > lows[-2].price
        result["lower_low"] = lows[-1].price < lows[-2].price

    if result["higher_high"] and result["higher_low"]:
        result.update(bias="bullish", label="HH + HL")
    elif result["lower_high"] and result["lower_low"]:
        result.update(bias="bearish", label="LH + LL")
    elif result["higher_high"] or result["higher_low"]:
        result.update(bias="bullish_weak", label="โครงสร้างเริ่มยกตัว")
    elif result["lower_high"] or result["lower_low"]:
        result.update(bias="bearish_weak", label="โครงสร้างเริ่มอ่อนตัว")
    return result


def detect_latest_structure_event(df: pd.DataFrame, highs: list[Swing], lows: list[Swing], prior_bias: str = "neutral") -> StructureEvent | None:
    """Detect a close beyond the latest confirmed swing; classify BOS/CHoCH from prior bias."""
    if df.empty:
        return None
    close = float(df["Close"].iloc[-1])
    stamp = df.index[-1]
    candidates: list[StructureEvent] = []
    if highs and close > highs[-1].price:
        kind = "CHoCH" if prior_bias.startswith("bearish") else "BOS"
        candidates.append(StructureEvent(kind, "bullish", highs[-1].price, stamp, True))
    if lows and close < lows[-1].price:
        kind = "CHoCH" if prior_bias.startswith("bullish") else "BOS"
        candidates.append(StructureEvent(kind, "bearish", lows[-1].price, stamp, True))
    if not candidates:
        return None
    return candidates[-1]
