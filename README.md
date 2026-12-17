# Adaptive Hybrid Trading Analyst

ระบบวิเคราะห์กราฟทองคำ (XAUUSD) และ Bitcoin (BTCUSD) ด้วย Python + Streamlit

## ความสามารถในรุ่นเริ่มต้น
- เลือกสินทรัพย์ XAUUSD และ BTCUSD
- ดูกราฟแท่งเทียนหลายกรอบเวลา M5, M15, H1, H4 และ D1
- คำนวณ EMA 20/50/200, RSI และ ATR
- ตรวจจับ Swing High/Low, โครงสร้าง HH/HL/LH/LL, แนวรับแนวต้าน และ FVG เบื้องต้น
- แสดงโหมด Analysis Mode และ Trading Mode
- สร้างผลประเมิน BUY / SELL / WAIT พร้อมระดับราคาอ้างอิงจาก ATR
- อัปโหลดและแสดงภาพกราฟเพื่อใช้ประกอบการวิเคราะห์

## เริ่มใช้งานในเครื่อง
```bash
pip install -r requirements.txt
streamlit run app.py
```

## เผยแพร่เป็นเว็บไซต์
1. เชื่อม GitHub กับ Streamlit Community Cloud
2. เลือก repository นี้
3. เลือก branch `main` และไฟล์ `app.py`
4. Deploy

## ข้อจำกัดที่ต้องทราบ
- ใช้ Yahoo Finance เป็นแหล่งข้อมูลฟรีในรุ่นเริ่มต้น ข้อมูลอาจล่าช้า จำกัดช่วงย้อนหลัง และราคา XAUUSD อาจไม่ตรงกับโบรกเกอร์
- กฎ SMC/ICT เป็นการตรวจจับเชิงกฎแบบเริ่มต้น ไม่ใช่มาตรฐานสากลหรือการยืนยันสัญญาณขั้นสูง
- การอัปโหลดภาพยังเป็นการแสดงภาพ ไม่ได้อ่านภาพด้วย AI
- สัญญาณเป็นผลทดลองเพื่อการศึกษา ยังไม่ผ่านการทดสอบย้อนหลังอย่างเพียงพอ และไม่ส่งคำสั่งซื้อขายจริง

## แผนพัฒนาถัดไป
1. เพิ่มการตรวจจับ BOS, CHoCH และ MSS ที่ยืนยันด้วย pivot
2. เพิ่ม Trendline, Supply/Demand, Order Block และ liquidity zones
3. เพิ่ม ICT Killzones, OTE, AMD และ SMT Divergence
4. เพิ่ม multi-timeframe confluence และตัวกรองข่าว
5. เพิ่ม Backtest, paper trading, สถิติ win rate, profit factor และ drawdown
6. เพิ่มระบบแจ้งเตือน Telegram หลังทดสอบความถูกต้อง
