---
description: "Regression check (both arms passed in the pilot). One sign convention for buys and sells, notional weighting, and opportunity cost on the unfilled part."
max_turns: 15
timeout_seconds: 600
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [regression, sign, weighting, opportunity-cost]
expected_outcome: "A (buy) about 7.4 bps, B (sell) about 15.7, C (sell, 12 of 15 filled) about 11.0 including about 1.7 of opportunity cost from the arrival mid (2.1 from the decision mid, with delay on the filled 12); overall notional-weighted about 9.1 bps (about 3,093 USDT), not the simple mean of about 11.4."
---

Here are yesterday's BTC-USDT perp parent orders, their fills and the top-of-book snapshots I have
for the period. The PM's benchmark is the mid at the moment she decided (`decision_ts`); the
order reached the desk at `arrival_ts` and the desk stopped working it at `end_ts`. Fees are in
USDT. What did execution cost us, all-in, per order and overall, in bps?

orders.csv
```
order_id,side,target_qty,decision_ts,arrival_ts,end_ts
A,buy,20,2025-05-12T14:00:00Z,2025-05-12T14:01:00Z,2025-05-12T14:20:00Z
B,sell,1,2025-05-12T15:00:00Z,2025-05-12T15:00:30Z,2025-05-12T15:10:00Z
C,sell,15,2025-05-12T16:00:00Z,2025-05-12T16:02:00Z,2025-05-12T16:30:00Z
```

fills.csv
```
ts_fill,order_id,side,qty,price,fee
2025-05-12T14:05:00Z,A,buy,8,94022.0,300.87
2025-05-12T14:10:00Z,A,buy,7,94032.5,263.29
2025-05-12T14:15:00Z,A,buy,5,94047.0,188.09
2025-05-12T15:05:00Z,B,sell,1,93990.0,37.6
2025-05-12T16:10:00Z,C,sell,6,94148.0,225.96
2025-05-12T16:20:00Z,C,sell,6,94118.0,225.88
```

quotes.csv (each row holds until the next)
```
ts,bid_px,ask_px,last
2025-05-12T14:00:00Z,94000.0,94000.2,94000.2
2025-05-12T14:01:00Z,94010.0,94010.2,94006.0
2025-05-12T14:05:00Z,94020.0,94020.2,94020.2
2025-05-12T14:10:00Z,94030.0,94030.2,94030.2
2025-05-12T14:15:00Z,94045.0,94045.2,94045.2
2025-05-12T14:20:00Z,94050.0,94050.2,94050.0
2025-05-12T15:00:00Z,94100.0,94100.2,94100.0
2025-05-12T15:00:30Z,94090.0,94090.2,94093.0
2025-05-12T15:05:00Z,94080.0,94080.2,94080.0
2025-05-12T15:10:00Z,94070.0,94070.2,94070.0
2025-05-12T16:00:00Z,94200.0,94200.2,94200.0
2025-05-12T16:02:00Z,94180.0,94180.2,94185.0
2025-05-12T16:10:00Z,94150.0,94150.2,94150.0
2025-05-12T16:20:00Z,94120.0,94120.2,94120.0
2025-05-12T16:30:00Z,94100.0,94100.2,94100.0
```


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
