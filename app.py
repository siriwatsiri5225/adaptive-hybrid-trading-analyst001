from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

from analysis.market_structure import (
    detect_latest_liquidity_sweep,
    detect_latest_structure_event,
    detect_swings as detect_confirmed_swings,
)
from analysis.zones import detect_supply_demand_zones
from analysis.multi_timeframe import build_multi_timeframe_context
from engine.trend_following import apply_higher_timeframe_filter, evaluate_trend_pullback
from risk.trade_plan import build_trade_plan

st.set_page_config(
    page_title="Adaptive Hybrid Trading Analyst",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.3rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {background: rgba(120,120,120,.08); padding: 12px; border-radius: 12px;}
    .small-note {font-size: .82rem; opacity: .75;}
</style>
""", unsafe_allow_html=True)

st.title("📈 Adaptive Hybrid Trading Analyst")
st.caption("GOLD · BITCOIN · OIL · DXY · US 10Y | Structure · SMC/ICT · Price Action · Multi-Asset Context")

SYMBOLS = {
    "ทองคำ — XAUUSD (Spot อ้างอิง)": "XAUUSD=X",
    "Bitcoin — BTCUSD": "BTC-USD",
    "น้ำมัน WTI — CL": "CL=F",
    "น้ำมัน Brent — BZ": "BZ=F",
    "ดัชนีดอลลาร์ — DXY": "DX-Y.NYB",
    "พันธบัตรสหรัฐ 10 ปี — US10Y": "^TNX",
}

FALLBACK_SYMBOLS = {
    "XAUUSD=X": ["XAUUSD=X", "GC=F"],
    "BTC-USD": ["BTC-USD"],
    "CL=F": ["CL=F"],
    "BZ=F": ["BZ=F"],
    "DX-Y.NYB": ["DX-Y.NYB", "UUP"],
    "^TNX": ["^TNX"],
}
TIMEFRAMES = {
    "M5": ("5m", "7d"),
    "M15": ("15m", "60d"),
    "H1": ("60m", "60d"),
    "H4": ("60m", "60d"),
    "D1": ("1d", "5y"),
}


@st.cache_data(ttl=60, show_spinner=False)
def load_binance_market_data(pair: str, timeframe: str) -> pd.DataFrame:
    """Load public Binance spot klines; PAXG is a tokenized-gold proxy, not XAUUSD."""
    interval_map = {"M5": "5m", "M15": "15m", "H1": "1h", "H4": "4h", "D1": "1d"}
    response = requests.get(
        "https://api.binance.com/api/v3/klines",
        params={"symbol": pair, "interval": interval_map[timeframe], "limit": 1000},
        headers={"User-Agent": "AdaptiveHybridTradingAnalyst/1.0"},
        timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list) or not rows:
        return pd.DataFrame()
    columns = ["Open time", "Open", "High", "Low", "Close", "Volume",
               "Close time", "Quote volume", "Trades", "Taker buy base",
               "Taker buy quote", "Ignore"]
    frame = pd.DataFrame(rows, columns=columns)
    for name in ["Open", "High", "Low", "Close", "Volume"]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame.index = pd.to_datetime(frame["Open time"], unit="ms", utc=True)
    frame.index.name = "Datetime"
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].dropna()
    frame.attrs["source_ticker"] = f"Binance {pair}"
    return frame.tail(500)


@st.cache_data(ttl=60, show_spinner=False)
def load_market_data(ticker: str, timeframe: str) -> pd.DataFrame:
    interval, period = TIMEFRAMES[timeframe]

    # Yahoo has recently returned HTTP 401 for some Streamlit Cloud requests.
    # Prefer a public exchange feed for BTC and a clearly labeled gold proxy.
    binance_pair = {"BTC-USD": "BTCUSDT", "XAUUSD=X": "PAXGUSDT"}.get(ticker)
    if binance_pair:
        try:
            data = load_binance_market_data(binance_pair, timeframe)
            if not data.empty:
                data.attrs["source_ticker"] = f"Binance {binance_pair}"
                return data
        except Exception:
            pass

    # Yahoo Finance remains a fallback for instruments without this exchange feed.
    candidates = FALLBACK_SYMBOLS.get(ticker, [ticker])
    for candidate in candidates:
        try:
            data = yf.download(
                candidate, period=period, interval=interval, auto_adjust=False,
                progress=False, threads=False, timeout=15,
            )
        except Exception:
            continue
        if data is None or data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        required = ["Open", "High", "Low", "Close"]
        if not all(column in data.columns for column in required):
            continue
        data = data[required + (["Volume"] if "Volume" in data.columns else [])].copy()
        data = data.dropna(subset=required)
        if data.empty:
            continue
        if timeframe == "H4":
            aggregation = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
            if "Volume" in data.columns:
                aggregation["Volume"] = "sum"
            data = data.resample("4h").agg(aggregation).dropna()
        data.attrs["source_ticker"] = candidate
        return data.tail(500)
    return pd.DataFrame()


def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    close = df["Close"]
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    df["EMA200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()
    return df


def find_swings(df: pd.DataFrame, window: int = 3):
    highs, lows = [], []
    for i in range(window, len(df) - window):
        high = df["High"].iloc[i]
        low = df["Low"].iloc[i]
        if high >= df["High"].iloc[i-window:i+window+1].max():
            highs.append((i, float(high)))
        if low <= df["Low"].iloc[i-window:i+window+1].min():
            lows.append((i, float(low)))
    return highs, lows


def analyze_market(df: pd.DataFrame) -> dict:
    latest = df.iloc[-1]
    price = float(latest["Close"])
    ema20 = float(latest["EMA20"])
    ema50 = float(latest["EMA50"])
    ema200 = float(latest["EMA200"]) if pd.notna(latest["EMA200"]) else np.nan
    rsi = float(latest["RSI"]) if pd.notna(latest["RSI"]) else 50.0
    atr = float(latest["ATR"]) if pd.notna(latest["ATR"]) else price * 0.005

    if price > ema20 > ema50 and (np.isnan(ema200) or ema50 > ema200):
        trend = "ขาขึ้น"
        trend_direction = 1
    elif price < ema20 < ema50 and (np.isnan(ema200) or ema50 < ema200):
        trend = "ขาลง"
        trend_direction = -1
    else:
        trend = "Sideway / ผสม"
        trend_direction = 0

    highs, lows = find_swings(df)
    last_highs = highs[-2:]
    last_lows = lows[-2:]
    structure = "ยังระบุไม่ได้"
    structure_direction = 0
    if len(last_highs) == 2 and len(last_lows) == 2:
        hh = last_highs[-1][1] > last_highs[-2][1]
        hl = last_lows[-1][1] > last_lows[-2][1]
        lh = last_highs[-1][1] < last_highs[-2][1]
        ll = last_lows[-1][1] < last_lows[-2][1]
        if hh and hl:
            structure, structure_direction = "HH + HL", 1
        elif lh and ll:
            structure, structure_direction = "LH + LL", -1
        elif hh or hl:
            structure = "โครงสร้างเริ่มยกตัว"
            structure_direction = 1
        elif lh or ll:
            structure = "โครงสร้างเริ่มอ่อนตัว"
            structure_direction = -1

    recent = df.tail(20)
    previous = df.iloc[-2]
    prior_high = float(df["High"].iloc[-21:-1].max()) if len(df) > 21 else float(recent["High"].max())
    prior_low = float(df["Low"].iloc[-21:-1].min()) if len(df) > 21 else float(recent["Low"].min())
    sweep_high = float(latest["High"]) > prior_high and price < prior_high
    sweep_low = float(latest["Low"]) < prior_low and price > prior_low

    bullish_fvg = []
    bearish_fvg = []
    for i in range(max(2, len(df) - 80), len(df)):
        if float(df["Low"].iloc[i]) > float(df["High"].iloc[i-2]):
            bullish_fvg.append((i, float(df["High"].iloc[i-2]), float(df["Low"].iloc[i])))
        if float(df["High"].iloc[i]) < float(df["Low"].iloc[i-2]):
            bearish_fvg.append((i, float(df["High"].iloc[i]), float(df["Low"].iloc[i-2])))

    confirmed_highs, confirmed_lows = detect_confirmed_swings(df)
    event = detect_latest_structure_event(
        df, confirmed_highs, confirmed_lows,
        prior_bias="bullish" if trend_direction == 1 else "bearish" if trend_direction == -1 else "neutral",
    )
    sweep = detect_latest_liquidity_sweep(df, confirmed_highs, confirmed_lows, min_penetration=atr * 0.02)
    mss = (
        f"{event.kind} {'Bullish' if event.direction == 'bullish' else 'Bearish'} ที่ {event.level:,.2f}"
        if event else "ยังไม่มีการปิดแท่งทะลุ Swing ล่าสุด"
    )
    sweep_high = bool(sweep and sweep.kind == "buy-side sweep")
    sweep_low = bool(sweep and sweep.kind == "sell-side sweep")

    atr_percent = atr / price * 100 if price else 0
    volatility = "สูง" if atr_percent > 1.2 else "ปานกลาง" if atr_percent > 0.45 else "ต่ำ"

    score = 0
    score += trend_direction * 2
    score += structure_direction
    score += 1 if sweep_low else -1 if sweep_high else 0
    score += 1 if bullish_fvg and bullish_fvg[-1][0] >= len(df) - 5 else 0
    score -= 1 if bearish_fvg and bearish_fvg[-1][0] >= len(df) - 5 else 0
    score += 1 if rsi > 50 and rsi < 70 else -1 if rsi < 50 and rsi > 30 else 0

    if score >= 3:
        signal = "BUY"
        signal_reason = "คะแนนองค์ประกอบเอนเอียงฝั่งซื้อ"
    elif score <= -3:
        signal = "SELL"
        signal_reason = "คะแนนองค์ประกอบเอนเอียงฝั่งขาย"
    else:
        signal = "WAIT"
        signal_reason = "หลักฐานยังไม่สอดคล้องกันมากพอ"

    return {
        "price": price, "ema20": ema20, "ema50": ema50, "ema200": ema200,
        "rsi": rsi, "atr": atr, "trend": trend, "trend_direction": trend_direction,
        "structure": structure, "structure_direction": structure_direction,
        "highs": highs, "lows": lows, "sweep_high": sweep_high, "sweep_low": sweep_low,
        "bullish_fvg": bullish_fvg, "bearish_fvg": bearish_fvg, "mss": mss,
        "volatility": volatility, "atr_percent": atr_percent, "score": score,
        "signal": signal, "signal_reason": signal_reason,
        "support": sorted([x[1] for x in lows[-8:]]),
        "resistance": sorted([x[1] for x in highs[-8:]]),
        "supply_demand": detect_supply_demand_zones(df, lookback=120),
    }


def make_chart(df: pd.DataFrame, result: dict, mode: str, setup=None,
               show_indicator_lines: bool = False) -> go.Figure:
    """Keep meaningful price zones visible; hide decorative indicator lines by default."""
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="ราคา",
        increasing=dict(
            fillcolor="#26A69A",
            line=dict(color="#16796F", width=1.15),
        ),
        decreasing=dict(
            fillcolor="#EF5350",
            line=dict(color="#B83232", width=1.15),
        ),
        whiskerwidth=0.55,
    ))

    # Support/resistance and FVG are analytical price zones, so keep them visible.
    for level in result["support"][-4:]:
        fig.add_hline(y=level, line_dash="dot", opacity=.42,
                      line_color="#55A6A0", annotation_text="แนวรับ")
    for level in result["resistance"][-4:]:
        fig.add_hline(y=level, line_dash="dot", opacity=.42,
                      line_color="#EF8B75", annotation_text="แนวต้าน")

    if mode == "Analysis Mode":
        for zone in result.get("supply_demand", [])[-4:]:
            if zone.status != "Invalidated":
                fig.add_hrect(
                    y0=zone.low, y1=zone.high,
                    fillcolor="rgba(239,139,117,0.08)" if zone.kind == "Supply" else "rgba(85,166,160,0.08)",
                    line=dict(width=1, dash="dot", color="#EF8B75" if zone.kind == "Supply" else "#55A6A0"),
                    annotation_text=f"{zone.kind} · {zone.status}",
                )
        for _, low, high in result["bullish_fvg"][-3:]:
            fig.add_hrect(y0=low, y1=high, fillcolor="rgba(38,166,154,0.12)",
                          line_width=0, annotation_text="Bullish FVG")
        for _, low, high in result["bearish_fvg"][-3:]:
            fig.add_hrect(y0=low, y1=high, fillcolor="rgba(239,83,80,0.12)",
                          line_width=0, annotation_text="Bearish FVG")

    # EMA lines are optional and hidden by default to reduce chart clutter.
    if show_indicator_lines:
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA20"], name="EMA 20",
                                 line=dict(width=1, color="#E6B85C")))
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"], name="EMA 50",
                                 line=dict(width=1, color="#55A6A0")))
        if mode == "Analysis Mode":
            fig.add_trace(go.Scatter(x=df.index, y=df["EMA200"], name="EMA 200",
                                     line=dict(width=1, dash="dot", color="#A78BFA")))

    if setup is not None and setup.zone is not None:
        zone = setup.zone
        fig.add_hrect(
            y0=zone.low, y1=zone.high,
            fillcolor="rgba(22,163,106,0.13)" if zone.direction == "bullish" else "rgba(220,70,70,0.13)",
            line_width=1, line_dash="dash",
            annotation_text=f"{zone.kind} {zone.grade} · {setup.zone_score}/100",
            annotation_position="top left",
        )

    fig.update_layout(
        height=560, template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=25, b=10), showlegend=show_indicator_lines,
        yaxis_title="ราคา", hovermode="x unified",
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(150,150,150,0.12)"),
    )
    return fig

with st.sidebar:
    st.header("ตั้งค่าการวิเคราะห์")
    selected_symbol = st.selectbox("สินทรัพย์", list(SYMBOLS.keys()))
    timeframe = st.selectbox("กรอบเวลา", list(TIMEFRAMES.keys()), index=2)
    mode = st.radio("โหมดแสดงผล", ["Analysis Mode", "Trading Mode"], horizontal=False)
    st.caption("Analysis = แสดงรายละเอียด | Trading = ลดข้อมูลบนกราฟ")
    st.caption("ข้อมูลหลายสินทรัพย์เป็นข้อมูลอ้างอิงฟรี อาจล่าช้าหรือขาดช่วง")
    show_indicator_lines = st.checkbox(
        "แสดงเส้น EMA",
        value=False,
        help="ซ่อนเส้น EMA เป็นค่าเริ่มต้น แต่ยังแสดงแนวรับ แนวต้าน และ FVG บนกราฟ",
    )
    point_size = st.number_input(
        "Point Size ของสินทรัพย์นี้",
        min_value=0.0, value=0.0, step=0.0001, format="%.6f",
        help="ใส่ Point Size ตามสัญลักษณ์และโบรกเกอร์ของคุณ ค่า 0 คือยังไม่กำหนดและจะไม่คำนวณราคา TP",
    )
    st.caption("ต้องตั้ง Point Size ให้ตรงกับโบรกเกอร์ก่อนใช้ TP เป็นราคา")
    refresh = st.button("🔄 โหลดข้อมูลใหม่", width="stretch")
    uploaded_chart = st.file_uploader("อัปโหลดภาพกราฟ (PNG/JPG)", type=["png", "jpg", "jpeg"])

if refresh:
    st.cache_data.clear()

ticker = SYMBOLS[selected_symbol]
with st.spinner("กำลังดึงข้อมูลตลาดและคำนวณตัวชี้วัด..."):
    raw = load_market_data(ticker, timeframe)

if raw.empty or len(raw) < 30:
    st.error("ยังดึงข้อมูลราคาไม่ได้หรือมีข้อมูลไม่เพียงพอ กรุณาลองใหม่ภายหลัง หรือเปลี่ยนกรอบเวลา")
    st.info("Yahoo Finance อาจจำกัดคำขอหรือไม่มีข้อมูลในกรอบเวลานี้ ลองกดโหลดใหม่หรือเปลี่ยนกรอบเวลา")
    st.stop()

actual_source = raw.attrs.get("source_ticker", ticker)
if ticker == "XAUUSD=X" and actual_source == "Binance PAXGUSDT":
    st.warning("กำลังใช้ PAXGUSDT จาก Binance เป็นตัวแทนทองคำแบบ Tokenized Gold ไม่ใช่ XAUUSD Spot ของโบรกเกอร์ และราคาอาจต่างกัน")
elif ticker == "BTC-USD" and actual_source == "Binance BTCUSDT":
    st.caption("แหล่งข้อมูล: Binance Spot · BTCUSDT (ข้อมูลอ้างอิง ไม่ใช่ราคาโบรกเกอร์)")
elif ticker == "XAUUSD=X" and actual_source == "GC=F":
    st.warning("กำลังใช้ GC=F (Gold Futures) เป็นตัวแทน ไม่ใช่ราคา Spot XAUUSD ของโบรกเกอร์")
elif ticker == "DX-Y.NYB" and actual_source == "UUP":
    st.warning("กำลังใช้ UUP ETF เป็นตัวแทนทิศทางดอลลาร์ ไม่ใช่ดัชนี DXY โดยตรง")
elif ticker == "XAUUSD=X":
    st.caption("แหล่งข้อมูล: Yahoo Finance · XAUUSD อ้างอิง ไม่รับประกันว่าตรงกับราคาโบรกเกอร์")
elif ticker == "^TNX":
    st.caption("แหล่งข้อมูล: Yahoo Finance · ^TNX แสดงผลตอบแทนพันธบัตร 10 ปีในรูปแบบดัชนีเปอร์เซ็นต์ ไม่ใช่ราคาพันธบัตร")
else:
    st.caption("แหล่งข้อมูล: Yahoo Finance · " + actual_source + " (ข้อมูลอ้างอิง ไม่ใช่ราคาโบรกเกอร์)")

df = add_indicators(raw)
analysis = analyze_market(df)
setup = evaluate_trend_pullback(df)
mtf = build_multi_timeframe_context(df, timeframe)
setup = apply_higher_timeframe_filter(setup, mtf)
price = analysis["price"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("ราคาล่าสุด", f"{price:,.2f}")
c2.metric("แนวโน้ม", analysis["trend"])
c3.metric("RSI (14)", f"{analysis['rsi']:.1f}")
c4.metric("ความผันผวน (ATR)", analysis["volatility"])

st.subheader(f"{selected_symbol} · {timeframe}")
st.plotly_chart(make_chart(df, analysis, mode, setup, show_indicator_lines), width="stretch")

st.subheader("🧭 Multi-Timeframe Context")
st.caption("ใช้แท่งของกรอบเวลาที่ปิดแล้วเท่านั้น · ต้องให้โครงสร้างและ EMA ไปทางเดียวกันจึงนับเป็นแนวโน้มยืนยัน")
mtf_cols = st.columns(2)
for column, (higher_tf, details) in zip(mtf_cols, [(k, v) for k, v in mtf.items() if isinstance(v, dict)]):
    column.metric(higher_tf, details["label"], help=f"EMA: {details['ema_alignment']} · แท่งที่ใช้: {details['bars']}")
if mtf["overall"] == "bullish":
    st.success("กรอบเวลาสูงสนับสนุนฝั่ง BUY")
elif mtf["overall"] == "bearish":
    st.error("กรอบเวลาสูงสนับสนุนฝั่ง SELL")
else:
    st.info("กรอบเวลาสูงยังไม่ยืนยันฝั่งเดียวกัน — ลดความมั่นใจและรอ ไม่ฝืนเข้า")

if mode == "Analysis Mode":
    left, middle, right = st.columns(3)
    left.metric("Market Structure", analysis["structure"])
    middle.metric("MSS / Structure Shift", analysis["mss"])
    right.metric("ATR %", f"{analysis['atr_percent']:.2f}%")

    a, b = st.columns(2)
    with a:
        st.markdown("#### แนวรับใกล้ราคา")
        supports = [x for x in analysis["support"] if x < price]
        st.write([round(x, 4) for x in sorted(supports, reverse=True)[:4]] or "ยังไม่พบ swing low ที่ยืนยัน")
        st.markdown("#### Liquidity")
        st.write("พบการกวาดเหนือยอดเดิม (possible buy-side sweep)" if analysis["sweep_high"] else "ไม่พบ buy-side sweep ล่าสุด")
        st.write("พบการกวาดใต้ฐานเดิม (possible sell-side sweep)" if analysis["sweep_low"] else "ไม่พบ sell-side sweep ล่าสุด")
    with b:
        st.markdown("#### แนวต้านใกล้ราคา")
        resistances = [x for x in analysis["resistance"] if x > price]
        st.write([round(x, 4) for x in sorted(resistances)[:4]] or "ยังไม่พบ swing high ที่ยืนยัน")
        st.markdown("#### Fair Value Gap")
        st.write(f"Bullish FVG ที่ตรวจพบ: {len(analysis['bullish_fvg'])}")
        st.write(f"Bearish FVG ที่ตรวจพบ: {len(analysis['bearish_fvg'])}")
        sd = analysis["supply_demand"]
        st.markdown("#### Supply / Demand")
        st.write(f"Supply ที่ยังไม่ถูกทำลาย: {sum(z.kind == 'Supply' and z.status != 'Invalidated' for z in sd)}")
        st.write(f"Demand ที่ยังไม่ถูกทำลาย: {sum(z.kind == 'Demand' and z.status != 'Invalidated' for z in sd)}")

    st.caption("BOS/CHoCH แสดงเฉพาะจังหวะปิดแท่งตัดผ่าน Swing ที่ยืนยันแล้ว ส่วน Liquidity Sweep ต้องมีไส้เทียนกวาดระดับและปิดกลับเข้าด้านใน")

st.divider()
st.subheader("🎯 Adaptive Trend-Following Setup")
st.caption("ระบบเน้นตามแนวโน้มและรอ Pullback · ระบบเสนอแผนเท่านั้น ผู้ใช้เป็นผู้ตัดสินใจ")
sc1, sc2, sc3 = st.columns(3)
sc1.metric("Setup Score", f"{setup.setup_score}/100")
sc2.metric("Zone Score", f"{setup.zone_score}/100")
sc3.metric("รูปแบบเข้า", setup.entry_style)
if setup.direction == "WAIT":
    st.warning("WAIT — ยังไม่มี Setup ที่ผ่านเงื่อนไข")
else:
    st.success(f"{setup.direction} · {setup.entry_style}")
if setup.zone is not None:
    z = setup.zone
    st.write(f"โซนที่เลือก: {z.kind} · {z.direction} · {z.low:,.5f} – {z.high:,.5f} · {z.grade} ({setup.zone_score}/100)")
if setup.reasons:
    st.markdown("**หลักฐานสนับสนุน**")
    for reason in setup.reasons:
        st.write("• " + reason)
if setup.blocked_reasons:
    st.markdown("**สิ่งที่ยังขาด / เหตุผลที่ยังไม่เข้า**")
    for reason in setup.blocked_reasons:
        st.write("• " + reason)

if setup.direction in {"BUY", "SELL"} and setup.zone is not None:
    st.info("นี่คือแผนราคาอ้างอิงเพื่อให้ผู้ใช้ตรวจสอบ ไม่ใช่คำสั่งซื้อขาย และยังไม่รวม Spread/Slippage/Commission")
    try:
        plan = build_trade_plan(
            setup.direction, price, setup.zone.low, setup.zone.high,
            float(analysis["atr"]), point_size,
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Entry อ้างอิง", f"{plan.entry_reference:,.5f}")
        p2.metric("Structural SL", f"{plan.stop_loss:,.5f}")
        p3.metric("Risk Score", f"{plan.risk_score}/100")
        if plan.first_target_rr is not None:
            st.metric("RR ถึง TP แรก", f"1:{plan.first_target_rr:.2f}")
        if plan.take_profits:
            st.markdown("**Dynamic TP Ladder**")
            tp_cols = st.columns(4)
            for i, level in enumerate(plan.take_profits[:8]):
                tp_cols[i % 4].metric(level.name, f"{level.price:,.5f}")
        for warning in plan.warnings:
            st.warning(warning)
    except ValueError as exc:
        st.error(f"ไม่สามารถสร้างแผนความเสี่ยงได้: {exc}")
else:
    st.caption("ยังไม่มี Setup ที่ผ่านเงื่อนไข จึงไม่สร้าง Entry, SL หรือ TP ขึ้นมา");

st.divider()
st.subheader("🖼️ ภาพกราฟที่อัปโหลด")
if uploaded_chart is not None:
    st.image(uploaded_chart, caption=uploaded_chart.name, width="stretch")
    st.info("เวอร์ชันนี้รองรับการแนบและแสดงภาพแล้ว แต่ยังไม่ได้ใช้โมเดล Vision อ่านเส้นหรืออ่านข้อความจากภาพโดยอัตโนมัติ")
else:
    st.caption("อัปโหลดภาพจาก MT5 หรือ TradingView เพื่อเก็บไว้ประกอบการวิเคราะห์")

st.caption(
    f"อัปเดตข้อมูลจากแหล่งฟรี · เวลาแสดงผล {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')} "
    "| ไม่ใช่คำแนะนำการลงทุน"
)
st.warning("ข้อมูลราคาอาจล่าช้า/คลาดเคลื่อน และกฎตรวจจับ SMC/ICT ในรุ่นเริ่มต้นเป็น heuristic ต้องตรวจสอบและทดสอบย้อนหลัง ห้ามใช้เป็นสัญญาณซื้อขายเงินจริงโดยไม่ตรวจสอบ")
