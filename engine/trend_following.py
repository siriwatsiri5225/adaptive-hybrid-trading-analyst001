from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import pandas as pd

from analysis.market_structure import (
    classify_structure,
    detect_latest_liquidity_sweep,
    detect_latest_structure_event,
    detect_swings,
)
from analysis.zones import Zone, detect_fvg_zones, detect_order_block_candidates, score_zone


@dataclass(frozen=True)
class SetupResult:
    direction: Literal["BUY", "SELL", "WAIT"]
    entry_style: Literal["Early", "Confirmation", "Wait"]
    setup_score: int
    zone_score: int
    zone: Zone | None
    reasons: tuple[str, ...]
    blocked_reasons: tuple[str, ...]
    trend_bias: str


def _nearest_zone(zones: list[Zone], price: float, bias: str, atr: float) -> Zone | None:
    candidates = [z for z in zones if z.direction == bias and z.high >= price - atr * 2 and z.low <= price + atr * 2]
    if not candidates:
        return None
    return min(candidates, key=lambda z: abs((z.low + z.high) / 2 - price))


def evaluate_trend_pullback(df: pd.DataFrame, swing_left: int = 3, swing_right: int = 3) -> SetupResult:
    """Evaluate a trend-following pullback candidate; never forces a trade."""
    if len(df) < max(50, swing_left + swing_right + 10):
        return SetupResult("WAIT", "Wait", 0, 0, None, (), ("ข้อมูลแท่งเทียนไม่เพียงพอ",), "neutral")
    required = {"Open", "High", "Low", "Close", "ATR"}
    if not required.issubset(df.columns):
        return SetupResult("WAIT", "Wait", 0, 0, None, (), ("ขาดคอลัมน์ OHLC หรือ ATR",), "neutral")

    highs, lows = detect_swings(df, swing_left, swing_right)
    structure = classify_structure(highs, lows)
    bias = structure["bias"]
    price = float(df["Close"].iloc[-1])
    atr = float(df["ATR"].iloc[-1])
    if not pd.notna(atr) or atr <= 0:
        return SetupResult("WAIT", "Wait", 0, 0, None, (), ("ATR ไม่พร้อมใช้งาน",), bias)
    if bias not in {"bullish", "bearish"}:
        return SetupResult("WAIT", "Wait", 0, 0, None, (), ("แนวโน้มจาก Swing ยังไม่ชัดเจน จึงไม่ฝืนเลือกฝั่ง",), bias)

    direction = "BUY" if bias == "bullish" else "SELL"
    zones = detect_fvg_zones(df)
    zones += detect_order_block_candidates(df)
    # Prefer unmitigated zones; touched zones remain available for analysis
    # but should not outrank a fresh pullback candidate.
    fresh_zones = [z for z in zones if z.fresh]
    zone = _nearest_zone(fresh_zones or zones, price, bias, atr)
    if zone is None:
        return SetupResult("WAIT", "Wait", 0, 0, None, (f"แนวโน้ม {bias} แต่ยังไม่พบโซน Pullback ที่อยู่ใกล้ราคา",), (), bias)

    sweep = detect_latest_liquidity_sweep(df, highs, lows, min_penetration=atr * 0.02)
    event = detect_latest_structure_event(df, highs, lows, prior_bias=bias)
    aligned_sweep = bool(
        sweep and (
            (bias == "bullish" and sweep.kind == "sell-side sweep")
            or (bias == "bearish" and sweep.kind == "buy-side sweep")
        )
    )
    zone_eval = score_zone(
        zone, trend_bias=bias,
        has_liquidity_sweep=aligned_sweep,
        has_structure_break=bool(event and event.direction == bias),
    )
    reasons = [f"โครงสร้างหลัก {structure['label']}", f"พบ {zone.kind} ฝั่ง {zone.direction}"]
    reasons.extend(zone_eval["reasons"])
    blocked: list[str] = []

    # Price must be in or very near the zone; no chasing after a large extension.
    distance = max(zone.low - price, price - zone.high, 0.0)
    if distance > atr * 0.35:
        blocked.append("ราคายังห่างจากโซนเกินเกณฑ์ ไม่ไล่ราคา")

    last = df.iloc[-1]
    candle_range = max(float(last["High"]) - float(last["Low"]), 1e-12)
    body = float(last["Close"]) - float(last["Open"])
    candle_direction = 1 if body > 0 else -1 if body < 0 else 0
    expected_direction = 1 if bias == "bullish" else -1
    rejection = candle_direction == expected_direction and abs(body) / candle_range >= 0.45
    confirmed = bool(event and event.direction == bias and event.kind in {"BOS", "CHoCH"})

    score = 20  # aligned major structure
    score += 15 if zone_eval["score"] >= 80 else 10 if zone_eval["score"] >= 70 else 0
    score += 15 if zone.fresh else 0
    score += 15 if rejection else 0
    score += 20 if confirmed else 0
    score += 10 if distance <= atr * 0.1 else 5 if distance <= atr * 0.35 else 0
    score = min(100, score)

    if confirmed and score >= 75 and not blocked:
        style = "Confirmation"
        reasons.append(f"พบ {event.kind} ยืนยันตามแนวโน้ม")
    elif rejection and score >= 65 and not blocked:
        style = "Early"
        reasons.append("แท่งล่าสุดมีแรงปฏิเสธราคาไปตามแนวโน้ม แต่ยังไม่ยืนยันโครงสร้างเต็มรูปแบบ")
    else:
        style = "Wait"
        if not rejection:
            blocked.append("ยังไม่มีแท่งปฏิเสธราคาที่ชัดเจน")
        if not confirmed:
            blocked.append("ยังไม่มี Structure Break ยืนยัน")

    if score < 65:
        blocked.append("คะแนน Setup ต่ำกว่าเกณฑ์เฝ้ารอสัญญาณ")
    if blocked:
        direction = "WAIT"
        style = "Wait"
    return SetupResult(direction, style, score, zone_eval["score"], zone, tuple(reasons), tuple(blocked), bias)



def apply_higher_timeframe_filter(setup: SetupResult, context: dict) -> SetupResult:
    """Block a setup only when both completed higher timeframes agree against it."""
    overall = context.get("overall", "neutral")
    if setup.direction == "WAIT" or overall == "neutral":
        return setup
    setup_bias = "bullish" if setup.direction == "BUY" else "bearish"
    if overall == setup_bias:
        return replace(
            setup,
            reasons=setup.reasons + ("กรอบเวลาสูง 2 ระดับสนับสนุนทิศทางเดียวกัน",),
        )
    blocked = setup.blocked_reasons + (
        "กรอบเวลาสูง 2 ระดับยืนยันสวนทางกับ Setup — ระงับสัญญาณและรอ",
    )
    return replace(
        setup,
        direction="WAIT",
        entry_style="Wait",
        blocked_reasons=blocked,
    )
