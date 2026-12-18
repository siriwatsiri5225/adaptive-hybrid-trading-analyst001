from __future__ import annotations

from dataclasses import dataclass

from risk.dynamic_tp import TakeProfitLevel, build_tp_ladder, validate_rr


@dataclass(frozen=True)
class TradePlan:
    direction: str
    entry_reference: float
    stop_loss: float
    take_profits: tuple[TakeProfitLevel, ...]
    first_target_rr: float | None
    risk_score: int
    warnings: tuple[str, ...]


def build_trade_plan(direction: str, entry: float, zone_low: float, zone_high: float,
                     atr: float, point_size: float, max_tp_levels: int = 10) -> TradePlan:
    """Build an illustrative structural stop and point-based TP ladder; not an order instruction."""
    if direction not in {"BUY", "SELL"}:
        raise ValueError("direction must be BUY or SELL")
    if not (0 < zone_low <= zone_high) or entry <= 0 or atr <= 0:
        raise ValueError("invalid entry, zone or ATR")
    buffer = atr * 0.2
    stop = zone_low - buffer if direction == "BUY" else zone_high + buffer
    if direction == "BUY" and stop >= entry:
        raise ValueError("BUY plan invalid: structural Stop Loss must be below entry")
    if direction == "SELL" and stop <= entry:
        raise ValueError("SELL plan invalid: structural Stop Loss must be above entry")
    if point_size < 0:
        raise ValueError("point_size cannot be negative")
    warnings: list[str] = []
    tps: tuple[TakeProfitLevel, ...] = ()
    rr = None
    score = 0
    if point_size > 0:
        levels = build_tp_ladder(entry, direction, point_size, max_levels=max_tp_levels)
        tps = tuple(levels)
        try:
            rr = validate_rr(entry, stop, levels[0].price, direction)
            score += 40 if rr >= 2 else 25 if rr >= 1.5 else 0
        except ValueError:
            warnings.append("TP แรกอยู่ผิดด้านของราคาเมื่อเทียบกับแผน หรือ Stop Loss ไม่เหมาะสม")
    else:
        warnings.append("ยังไม่กำหนด Point Size จึงยังคำนวณ TP และ RR ไม่ได้")
    risk_distance = abs(entry - stop)
    if risk_distance <= atr * 0.5:
        score += 25
    elif risk_distance <= atr * 1.5:
        score += 15
    else:
        warnings.append("ระยะ Stop Loss กว้างเมื่อเทียบกับ ATR")
    if zone_low <= entry <= zone_high:
        score += 20
    else:
        warnings.append("ราคาอ้างอิงอยู่นอกขอบเขตโซน")
    if rr is not None and rr < 2:
        warnings.append("RR ถึง TP แรกต่ำกว่า 1:2 ตามเกณฑ์ทดลอง จึงควร WAIT หรือรอจังหวะใหม่")
    score = min(100, score + (15 if not warnings else 0))
    return TradePlan(direction, entry, stop, tps, rr, score, tuple(warnings))
