import pandas as pd
import pytest

from risk.dynamic_tp import build_tp_ladder, validate_rr


def test_tp_ladder_has_500_point_steps_and_special_1250():
    levels = build_tp_ladder(2000.0, "BUY", point_size=0.01, max_levels=4)
    distances = [x.points_from_entry for x in levels]
    assert distances == [500, 1000, 1250, 1500, 2000]
    assert levels[0].price == 2005.0
    assert levels[2].price == 2012.5


def test_tp_ladder_sell_direction():
    levels = build_tp_ladder(100.0, "SELL", point_size=0.1, max_levels=2, special_points=())
    assert [x.price for x in levels] == [50.0, 0.0]


def test_rr_geometry():
    assert validate_rr(100, 95, 110, "BUY") == 2
    assert validate_rr(100, 105, 90, "SELL") == 2
    with pytest.raises(ValueError):
        validate_rr(100, 105, 110, "BUY")
