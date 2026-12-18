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


@dataclass(frozen=True)
class LiquidityPool:
    kind: Literal["buy-side", "sell-side"]
    level: float
    touches: int
    first_index: int
    last_index: int


@dataclass(frozen=True)
class LiquiditySweep:
    kind: Literal["buy-side sweep", "sell-side sweep"]
    level: float
    timestamp: object
    wick_extreme: float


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


def detect_latest_structure_event(
    df: pd.DataFrame,
    highs: list[Swing],
    lows: list[Swing],
    prior_bias: str = "neutral",
) -> StructureEvent | None:
    """Detect only a fresh close-cross of a previously confirmed swing level."""
    if len(df) < 2 or "Close" not in df:
        return None
    previous_close = float(df["Close"].iloc[-2])
    close = float(df["Close"].iloc[-1])
    stamp = df.index[-1]
    last_index = len(df) - 1
    candidates: list[StructureEvent] = []

    # A pivot must exist before the candle that breaks it. The previous close
    # must be on/inside the level; subsequent candles above it are not new BOS.
    eligible_highs = [s for s in highs if s.index < last_index - 1]
    eligible_lows = [s for s in lows if s.index < last_index - 1]
    if eligible_highs:
        level = eligible_highs[-1].price
        if previous_close <= level and close > level:
            kind = "CHoCH" if prior_bias.startswith("bearish") else "BOS"
            candidates.append(StructureEvent(kind, "bullish", level, stamp, True))
    if eligible_lows:
        level = eligible_lows[-1].price
        if previous_close >= level and close < level:
            kind = "CHoCH" if prior_bias.startswith("bullish") else "BOS"
            candidates.append(StructureEvent(kind, "bearish", level, stamp, True))
    return candidates[-1] if candidates else None


def detect_liquidity_pools(
    swings: list[Swing],
    kind: Literal["high", "low"],
    tolerance: float,
    min_touches: int = 2,
) -> list[LiquidityPool]:
    """Group nearby confirmed swing highs/lows into equal-high/low liquidity pools."""
    if tolerance < 0 or min_touches < 2:
        raise ValueError("tolerance must be non-negative and min_touches at least 2")
    ordered = sorted((s for s in swings if s.kind == kind), key=lambda s: s.index)
    groups: list[list[Swing]] = []
    for swing in ordered:
        match = next((g for g in groups
                      if abs(swing.price - sum(x.price for x in g) / len(g)) <= tolerance), None)
        if match is None:
            groups.append([swing])
        else:
            match.append(swing)
    pools = []
    for group in groups:
        if len(group) >= min_touches:
            level = sum(s.price for s in group) / len(group)
            pools.append(LiquidityPool(
                "buy-side" if kind == "high" else "sell-side",
                level, len(group), group[0].index, group[-1].index,
            ))
    return pools


def detect_latest_liquidity_sweep(
    df: pd.DataFrame,
    highs: list[Swing],
    lows: list[Swing],
    min_penetration: float = 0.0,
) -> LiquiditySweep | None:
    """Detect latest-candle wick through a prior confirmed swing and close back inside."""
    if df.empty or not {"High", "Low", "Close"}.issubset(df.columns):
        return None
    i = len(df) - 1
    high = float(df["High"].iloc[-1])
    low = float(df["Low"].iloc[-1])
    close = float(df["Close"].iloc[-1])
    eligible_highs = [s for s in highs if s.index < i]
    eligible_lows = [s for s in lows if s.index < i]
    candidates: list[LiquiditySweep] = []
    if eligible_highs:
        level = eligible_highs[-1].price
        if high > level + min_penetration and close < level:
            candidates.append(LiquiditySweep("buy-side sweep", level, df.index[-1], high))
    if eligible_lows:
        level = eligible_lows[-1].price
        if low < level - min_penetration and close > level:
            candidates.append(LiquiditySweep("sell-side sweep", level, df.index[-1], low))
    return candidates[-1] if candidates else None
