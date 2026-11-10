# ตาราง Round-Trip: ขายแต่ละครั้งตัดหุ้นจาก lot ไหน

ตั้งแต่ 0.2.8 ทุกครั้งที่รัน simulation ใน `TradingSimulation.ipynb` (ทั้งแบบวันเดียวและ **Run Several Days**)
engine จะสร้างตารางที่บอกว่าหุ้นที่ขายแต่ละครั้งมาจาก lot ไหน ไว้ใน `result/<team_name>/round_trips/`
เป็นตารางแบบเดียวกับ Table_1 และ Table_2 ในหัวข้อ Round-Trip ของกติกา Performance Metrics
ผู้จัดใช้โค้ดชุดเดียวกันนี้สร้างตารางจากผลแข่งจริงทุกคืน

ไม่ต้องเขียนโค้ดเพิ่ม และไม่ต้องรันเซลล์เพิ่ม แต่ถ้าอยากเปิดดูในตัว notebook ให้รันเซลล์ **Round-Trip Table** ท้าย notebook

## กติกาการจับคู่ (FIFO)

- **1 Buy order = 1 lot** ถึงจะได้หุ้นมาหลายครั้ง (หลาย fill) ก็นับเป็น lot เดียว และต้นทุนต่อหุ้นเฉลี่ยจากทุก fill
- **ขายตัดจาก lot ที่เก่าที่สุดของหุ้นตัวเดียวกันก่อน** ถ้า lot นั้นไม่พอก็ตัด lot ถัดไปต่อ ขาย 1 ครั้งจึงตัดได้หลาย lot
- **lot ที่ขายจนเหลือ 0 = 1 Round-Trip** ไม่ว่าจะแบ่งขายกี่ครั้ง ค่า Round-Trip Count, Win Rate และ Expected Payoff
  นับจากตรงนี้
- ต้นทุนและราคาขายรวมค่าธรรมเนียมและ VAT แล้ว P&L ในตารางจึงเป็นกำไรขาดทุนสุทธิ

ตารางสร้างใหม่ทั้งหมดจาก `<team>_transaction_log.csv` ทุกครั้ง log นี้เก็บทุก fill ตั้งแต่พอร์ตเริ่ม
ตารางจึงมี lot ที่ซื้อไว้วันก่อน ๆ ด้วย ถ้ารันด้วย `fresh_start = True` ตารางก็เริ่มใหม่ไปพร้อมพอร์ต

## ตัวอย่าง (กติกา Performance Metrics, Table_1 และ Table_2)

| Order | ซื้อ | ขาย | ตัดจาก lot | หุ้นคงเหลือ | Round-Trip |
|---|---:|---:|---|---:|---:|
| Lot1 | 1,000 | | | 1,000 | |
| Order2 | | 600 | 600 [Lot1] | 400 | |
| Order3 | | 400 | 400 [Lot1] | 0 | +1 (Lot1) |
| Lot4 | 800 | | | 800 | |
| Order5 | | 300 | 300 [Lot4] | 500 | |
| Lot6 | 500 | | | 1,000 | |
| Lot7 | 400 | | | 1,400 | |
| Lot8 | 1,000 | | | 2,400 | |
| Order9 | | 900 | 500 [Lot4] + 400 [Lot6] | 1,500 | +1 (Lot4) |
| Order10 | | 1,500 | 100 [Lot6] + 400 [Lot7] + 1,000 [Lot8] | 0 | +3 (Lot6, 7, 8) |

รวม 5 Round-Trip ในตารางจริง Lot ID คือเลข Buy order เช่น `20260909-ORD00002`
8 ตัวแรกเป็นวันที่ซื้อ ดูได้ทันทีว่า lot นั้นซื้อวันไหน

## 4 ไฟล์ใน `result/<team_name>/round_trips/`

### `<team>_rt_by_symbol.csv` หนึ่งแถวต่อหุ้น (เริ่มดูที่ไฟล์นี้)

| คอลัมน์ | ความหมาย |
|---|---|
| Buy orders / Sell orders | จำนวนคำสั่งซื้อ / ขายที่ได้หุ้น |
| Lots | จำนวน lot (= จำนวน Buy order) |
| Round-Trips | lot ที่ขายหมดแล้ว แยกเป็น Win / Loss / Breakeven (P&L มากกว่า / น้อยกว่า / เท่ากับ 0) |
| Open lots | lot ที่ยังขายไม่หมด |
| Realized P&L (closed lots) | P&L รวมของ lot ที่ขายหมดแล้ว |
| Outstanding Volume | หุ้นที่ยังถืออยู่ |
| Lots held overnight | lot ที่ถือข้ามวัน (Days held มากกว่า 0) |

แถว `TOTAL` สุดท้ายคือผลรวมทุกหุ้น

### `<team>_rt_lot_summary.csv` (Table_2) หนึ่งแถวต่อ lot

| คอลัมน์ | ความหมาย |
|---|---|
| Lot ID (= buy order) | เลข Buy order ที่เปิด lot นี้ |
| Opened at | เวลาที่ได้หุ้นครั้งแรก |
| Initial volume | จำนวนหุ้นที่ซื้อได้ทั้งหมดใน lot นี้ |
| Total Closed volume | ขายออกไปแล้วกี่หุ้น |
| Outstanding /Lot | ยังเหลือใน lot นี้กี่หุ้น |
| Closed at Order / Closed at | Sell order และเวลาที่ขายหุ้นสุดท้ายของ lot นี้ ถ้ายังไม่หมดจะเป็น `-` |
| Days held | ถือมากี่วัน นับเฉพาะวันที่มีรายการใน log ถ้าซื้อและขายวันเดียวกันจะเป็น 0 ถ้า lot ยังไม่ปิดจะนับถึงวันล่าสุดใน log |
| Round-Trip | 1 = ปิดแล้ว (นับเป็น 1 Round-Trip), 0 = ยังเปิดอยู่ |
| Cost/Share (incl. fees) | ต้นทุนต่อหุ้นรวมค่าธรรมเนียม เฉลี่ยจากทุก fill ของ Buy order นี้ |
| Lot P&L | P&L ของส่วนที่ขายไปแล้ว |
| Outcome | Win / Loss / Breakeven หรือ Open ถ้ายังไม่ปิด |

### `<team>_rt_order_flow.csv` (Table_1) หนึ่งแถวต่อคำสั่ง

| คอลัมน์ | ความหมาย |
|---|---|
| Buy volume / Sell volume | จำนวนหุ้นที่ซื้อ / ขายได้จากคำสั่งนี้ |
| FIFO Matched Volume | คำสั่งขายนี้ตัดหุ้นจาก lot ไหนกี่หุ้น เช่น `500 [20260909-ORD00004] + 400 [20260910-ORD00012]` |
| Outstanding Volume | หุ้นตัวนี้ที่ยังถืออยู่ทั้งหมดหลังคำสั่งนี้ |
| Round-Trip Trigger | คำสั่งขายนี้ทำให้ lot ปิดกี่ lot เช่น `+2` |
| Realized P&L | P&L ที่เกิดจากคำสั่งขายนี้ |

แถวเรียงตามหุ้น แล้วตามเวลาในหุ้นตัวเดียวกัน

### `<team>_rt_check.csv` ตารางตรงกับ engine ไหม

ตารางนี้คำนวณจาก transaction log แยกจาก engine แล้วเทียบกับที่ engine บันทึกไว้ใน `<team>_portfolio.json`
(lot ที่ปิดแล้วและหุ้นที่ยังถือ) สองทางที่ได้ผลเดียวกันยืนยันว่า Round-Trip ที่ใช้คิดคะแนนคือ lot ในตาราง

| คอลัมน์ | ความหมาย |
|---|---|
| First day / Last day / Days | ช่วงวันที่มีรายการใน log |
| Closed lots (table / engine) | lot ที่ปิดแล้ว นับจากตาราง / จาก engine ต้องเท่ากัน |
| Open lots (table / engine) | lot ที่ยังเปิด นับจากตาราง / จาก engine ต้องเท่ากัน |
| Lots that differ | lot ที่ตารางกับ engine ไม่ตรงกัน ถ้ามีจะแสดงรายการเป็นแถว `differs:` ต่อท้าย |
| Unmatched sell volume | หุ้นที่ขายโดยไม่มี lot ให้ตัด ต้องเป็น 0 |
| Result | `MATCH` หรือ `DIFFERENT` |

**ต้องได้ `MATCH`** ถ้าได้ `DIFFERENT` และไม่ได้แก้ไฟล์ใน `result/` เอง ให้แจ้งผู้จัดพร้อมไฟล์นี้

## เรียกเองจากโค้ด

```python
from tradeSim import RoundTrip

check = RoundTrip.build_tables("result/my_team", "my_team")   # None ถ้ายังไม่มีการซื้อขาย
dict(zip(RoundTrip.CHECK_COLUMNS, check))["Result"]           # "MATCH"
```

ฟังก์ชันนี้อ่านไฟล์ใน `result/` อย่างเดียว ไม่แก้พอร์ต
