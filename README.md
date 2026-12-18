# Adaptive Hybrid Trading Analyst

ระบบวิเคราะห์ตลาดหลายสินทรัพย์ด้วย Python + Streamlit โดยเริ่มจากข้อมูลอ้างอิงฟรี

## ขอบเขตสินทรัพย์
- Gold: ใช้ PAXGUSDT จาก Binance เป็นตัวแทนทองคำแบบ Tokenized Gold เมื่อ Yahoo ใช้งานไม่ได้ (ไม่ใช่ XAUUSD Spot ของโบรกเกอร์); ยังมี GC=F เป็น fallback อีกชั้น
- Bitcoin: ใช้ BTCUSDT จาก Binance Spot เมื่อ Yahoo ใช้งานไม่ได้
- น้ำมัน WTI: CL=F
- น้ำมัน Brent: BZ=F
- ดัชนีดอลลาร์: DX-Y.NYB (อาจ fallback เป็น UUP ETF ซึ่งเป็นเพียงตัวแทน)
- ผลตอบแทนพันธบัตรรัฐบาลสหรัฐ 10 ปี: ^TNX

ข้อมูลจาก Binance Spot และ Yahoo Finance ใช้เพื่อการศึกษาและพัฒนาระบบเท่านั้น ไม่ใช่ข้อมูลราคาเพื่อส่งคำสั่งซื้อขาย และอาจล่าช้า ขาดช่วง หรือมีข้อจำกัดของแต่ละสัญลักษณ์

## โครงสร้างปัจจุบัน
- `app.py`: Streamlit dashboard และตัวดึงข้อมูลตลาด
- `analysis/market_structure.py`: ตรวจจับ Swing ที่ยืนยันแล้ว, HH/HL/LH/LL, BOS/CHoCH แบบ fresh close-cross และ Liquidity Sweep / Equal High-Low
- `analysis/multi_timeframe.py`: สรุปแนวโน้มกรอบเวลาที่สูงกว่าโดยใช้แท่งที่ปิดแล้ว และต้องให้โครงสร้างกับ EMA สอดคล้องกัน
- `analysis/zones.py`: ตรวจจับ FVG พร้อมสถานะ Fresh/Touched/Mitigated, Order Block candidates และ Supply/Demand candidates
- `engine/trend_following.py`: ประเมิน Trend Following + Pullback เลือก Early/Confirmation/WAIT และระงับ Setup เมื่อกรอบเวลาสูง 2 ระดับยืนยันสวนทาง
- `risk/dynamic_tp.py`: สร้าง TP Ladder ตาม Point Size ที่ผู้ใช้กำหนด และตรวจสอบ RR geometry
- `risk/trade_plan.py`: คำนวณ Stop Loss อ้างอิงขอบโซนและ ATR พร้อมประเมิน RR/ความเสี่ยงเบื้องต้น
- `tests/`: ชุดทดสอบโครงสร้าง Liquidity โซน และความถูกต้องของ Stop Loss/TP

## แนวทางกลยุทธ์ที่กำหนด
1. อ่านกราฟเปล่าและ Market Structure เป็นหลัก
2. เน้น Trend Following และ Pullback Entry ไม่ฝืนสวนแนวโน้ม
3. ใช้ Liquidity, OB, FVG, Supply/Demand, Support/Resistance และ Price Action ประกอบกัน
4. Adaptive Entry เลือก Early หรือ Confirmation ตามสภาพตลาด แต่ผู้ใช้เป็นผู้ตัดสินใจเอง
5. แยก Zone Quality, Setup Quality และ Risk/Execution Score
6. Dynamic TP วางเป้าหมายเป็นระยะ 500 จุดต่อขั้น โดยต้องกำหนด Point Size แยกตามสินทรัพย์และโบรกเกอร์ก่อนใช้งานจริง
7. ระบบแจ้งเตือนเท่านั้น ไม่มีการส่งคำสั่งซื้อขายเงินจริง

## ติดตั้งและเปิดใช้งาน
```bash
pip install -r requirements.txt
streamlit run app.py
```

## ทดสอบโมดูล
```bash
pip install pytest
pytest -q
```

## ข้อจำกัดและสถานะการพัฒนา
- โมดูล Structure, Zone และ Trend Pullback ที่เพิ่มเข้ามาเป็นฐานการพัฒนา ยังไม่ใช่ระบบส่งสัญญาณที่ผ่านการทดสอบเชิงสถิติ
- การคำนวณราคา TP จะทำงานเมื่อผู้ใช้ระบุ Point Size ที่ถูกต้องของสินทรัพย์และโบรกเกอร์เท่านั้น ค่าเริ่มต้นไม่กำหนด Point Size เพื่อป้องกันการแสดงราคาเป้าหมายผิดหน่วย
- FVG และ OB detection เป็น heuristic ตามกฎที่ระบุในโค้ด ต้องทดสอบและปรับนิยามก่อนใช้งานจริง
- คะแนนโซนเป็นคะแนนตามกฎ ไม่ใช่เปอร์เซ็นต์โอกาสชนะ
- Multi-Timeframe context แสดงกรอบเวลาสูง 2 ระดับจากแท่งที่ปิดแล้ว และระงับ Setup เมื่อทั้งสองกรอบยืนยันสวนทางกัน; หากกรอบเวลาสูงยังไม่ชัด จะไม่บังคับทิศทาง
- การวิเคราะห์หลายสินทรัพย์ยังเป็นการแสดงข้อมูลแยกสินทรัพย์ ยังไม่ได้คำนวณ Cross-Asset Confirmation อย่างสมบูรณ์
- การอัปโหลดภาพกราฟยังเป็นการแสดงภาพ ไม่ได้อ่านภาพด้วย AI
- Telegram, Backtest, Paper Trading, ML และ Cross-Asset Confirmation ยังอยู่ในแผนพัฒนาต่อไป
- ห้ามใช้ผลวิเคราะห์รุ่นทดลองเป็นคำแนะนำหรือคำสั่งซื้อขายเงินจริงโดยไม่ตรวจสอบและทดสอบอย่างเพียงพอ
