from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TakeProfitLevel:
    name: str
    points_from_entry: int
    price: float


def build_tp_ladder(entry: float, direction: str, point_size: float, step_points: int = 500,
                    max_levels: int = 20, special_points: tuple[int, ...] = (1250,)) -> list[TakeProfitLevel]:
    """Build TP levels in broker points. point_size must be explicitly configured per instrument."""
    if direction not in {"BUY", "SELL"}:
        raise ValueError("direction must be BUY or SELL")
    if entry <= 0 or point_size <= 0 or step_points <= 0 or max_levels < 1:
        raise ValueError("entry, point_size, step_points and max_levels must be positive")
    points = set(range(step_points, step_points * (max_levels + 1), step_points))
    points.update(p for p in special_points if p > 0)
    levels = []
    sign = 1 if direction == "BUY" else -1
    for p in sorted(points):
        price = entry + sign * p * point_size
        levels.append(TakeProfitLevel(f"TP{p}", p, round(price, 10)))
    return levels


def validate_rr(entry: float, stop: float, target: float, direction: str) -> float:
    """Return reward/risk ratio; reject invalid stop/target geometry."""
    if direction == "BUY":
        risk, reward = entry - stop, target - entry
    elif direction == "SELL":
        risk, reward = stop - entry, entry - target
    else:
        raise ValueError("direction must be BUY or SELL")
    if risk <= 0 or reward <= 0:
        raise ValueError("Stop Loss and Take Profit are on the wrong side of entry")
    return reward / risk
