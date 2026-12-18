import pandas as pd
import pytest

from analysis.multi_timeframe import build_multi_timeframe_context


def make_data(periods=1800):
    index = pd.date_range('2026-01-01', periods=periods, freq='5min', tz='UTC')
    close = pd.Series(range(periods), index=index, dtype=float) + 100
    return pd.DataFrame({'Open': close - 0.2, 'High': close + 0.5, 'Low': close - 0.5, 'Close': close, 'Volume': 10}, index=index)


def test_mtf_returns_two_higher_timeframes_and_overall():
    result = build_multi_timeframe_context(make_data(), 'M5')
    assert '1h' in result and '4h' in result
    assert result['overall'] in {'bullish', 'bearish', 'neutral'}
    assert result['agreement'] in {'สอดคล้องกัน', 'ยังไม่สอดคล้องกัน'}


def test_mtf_rejects_unknown_timeframe():
    with pytest.raises(ValueError):
        build_multi_timeframe_context(make_data(), 'M3')
