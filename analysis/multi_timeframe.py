from __future__ import annotations

import pandas as pd

from analysis.market_structure import classify_structure, detect_swings


HIGHER_TIMEFRAMES = {
    'M5': ('1h', '4h'),
    'M15': ('1h', '4h'),
    'H1': ('4h', '1d'),
    'H4': ('1d', '1w'),
    'D1': ('1w', '1mo'),
}


def _closed_bars(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    aggregation = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
    if 'Volume' in df.columns:
        aggregation['Volume'] = 'sum'
    bars = df.resample(rule, label='right', closed='right').agg(aggregation).dropna(subset=['Open', 'High', 'Low', 'Close'])
    if bars.empty:
        return bars
    if pd.Timestamp(df.index[-1]) < pd.Timestamp(bars.index[-1]):
        bars = bars.iloc[:-1]
    return bars


def _bias(df: pd.DataFrame) -> dict:
    if len(df) < 25:
        return {'bias': 'neutral', 'label': 'ข้อมูลไม่พอ', 'ema_alignment': 'ไม่พร้อม', 'bars': len(df)}
    close = df['Close'].astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
    ema50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
    highs, lows = detect_swings(df, left=2, right=2)
    structure = classify_structure(highs, lows)
    if close.iloc[-1] > ema20 > ema50:
        alignment = 'ขาขึ้น'
    elif close.iloc[-1] < ema20 < ema50:
        alignment = 'ขาลง'
    else:
        alignment = 'ผสม'
    bias = structure['bias']
    if bias == 'bullish' and alignment == 'ขาขึ้น':
        label = 'ขาขึ้นสอดคล้อง'
    elif bias == 'bearish' and alignment == 'ขาลง':
        label = 'ขาลงสอดคล้อง'
    else:
        bias, label = 'neutral', 'ยังไม่สอดคล้อง'
    return {'bias': bias, 'label': label, 'ema_alignment': alignment, 'bars': len(df)}


def build_multi_timeframe_context(df: pd.DataFrame, timeframe: str) -> dict:
    if timeframe not in HIGHER_TIMEFRAMES:
        raise ValueError(f'Unsupported timeframe: {timeframe}')
    context = {}
    for higher_tf, rule in zip(HIGHER_TIMEFRAMES[timeframe], HIGHER_TIMEFRAMES[timeframe]):
        context[higher_tf] = _bias(_closed_bars(df, rule))
    biases = [item['bias'] for item in context.values()]
    overall = 'bullish' if biases and all(x == 'bullish' for x in biases) else 'bearish' if biases and all(x == 'bearish' for x in biases) else 'neutral'
    context['overall'] = overall
    context['agreement'] = 'สอดคล้องกัน' if overall != 'neutral' else 'ยังไม่สอดคล้องกัน'
    return context
