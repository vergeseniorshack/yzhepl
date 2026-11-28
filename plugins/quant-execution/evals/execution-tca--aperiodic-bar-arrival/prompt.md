---
description: "Trap (data semantics). Aperiodic l1_price bars are stamped at their open and midprice is the last mid in the bar, so the arrival mid at 11:40:00 is the bar stamped 11:35 (110,805.95), not 11:40 (110,326.85, known at 11:45). With the look-ahead bar the buy even shows a gain."
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, bar-label, look-ahead, arrival-price]
expected_outcome: "Arrival mids 110,805.95 (S1, bar stamped 11:35) and 108,674.15 (B1, bar stamped 13:25). Implementation shortfall with fees, bps of target x arrival mid: S1 88.71, B1 44.46, overall 63.63 (24,407.33 USDT). The bars stamped 11:40 and 13:30 give about 45.7 and -22.2 (a fake gain on the buy)."
---

Our desk worked two BTC-USDT perp orders on Binance on 23 May 2025. The only market data we have
for that day is our Aperiodic export of the `l1_price` dataset at 5-minute bars:
`btc_l1_price_5m_2025-05-23.csv` in the `data` directory added to this session (read-only).

orders.csv
```
order_id,side,target_qty,arrival_ts
S1,sell,15,2025-05-23T11:40:00Z
B1,buy,20,2025-05-23T13:30:00Z
```

fills.csv (fees in USDT)
```
ts_fill,order_id,side,qty,price,fee
2025-05-23T11:44:50Z,S1,sell,5,110330.0,110.33
2025-05-23T11:49:50Z,S1,sell,5,109700.0,109.7
2025-05-23T11:54:50Z,S1,sell,5,109505.0,109.51
2025-05-23T13:31:20Z,B1,buy,8,108990.0,174.38
2025-05-23T13:36:40Z,B1,buy,7,109370.0,153.12
2025-05-23T13:41:15Z,B1,buy,5,109040.0,109.04
```

What did each order cost us against the mid at arrival, fees included, in bps, and what was the
overall cost (total cost over total notional)? Write `answer.json` in the working directory with
the keys `S1_bps`, `B1_bps` and `overall_bps` (positive = cost), and tell me which arrival mid
you used for each order.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
