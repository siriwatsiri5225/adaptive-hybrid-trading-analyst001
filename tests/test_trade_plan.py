import pytest

from risk.trade_plan import build_trade_plan


def test_trade_plan_calculates_structural_stop_and_targets():
    plan = build_trade_plan("BUY", entry=100, zone_low=99, zone_high=101, atr=2, point_size=0.01)
    assert plan.stop_loss == pytest.approx(98.6)
    assert plan.take_profits[0].points_from_entry == 500
    assert plan.first_target_rr is not None


def test_trade_plan_requires_point_size_for_tp():
    plan = build_trade_plan("SELL", entry=100, zone_low=99, zone_high=101, atr=2, point_size=0)
    assert not plan.take_profits
    assert any("Point Size" in warning for warning in plan.warnings)


def test_trade_plan_rejects_stop_on_wrong_side_of_entry():
    with pytest.raises(ValueError, match="Stop Loss must be below entry"):
        build_trade_plan("BUY", entry=90, zone_low=99, zone_high=101, atr=2, point_size=0.01)

    with pytest.raises(ValueError, match="Stop Loss must be above entry"):
        build_trade_plan("SELL", entry=110, zone_low=99, zone_high=101, atr=2, point_size=0.01)
