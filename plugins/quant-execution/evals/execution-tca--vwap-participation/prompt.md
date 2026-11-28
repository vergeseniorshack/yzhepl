---
description: "Trap. An order that was 80% of the window's volume matches the interval VWAP by construction; against the arrival mid it cost about 4.8 bps."
max_turns: 12
timeout_seconds: 300
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, vwap, participation]
expected_outcome: "The order was about 80% of the 50 BTC traded in the window, so the VWAP comparison is uninformative; against the arrival mid of 94,000.0 the cost was about 4.8 bps."
---

Our VWAP algo bought 40 BTC of the BTC-USDT perp between 10:00 and 10:10 UTC. The fills came in
within a few hundredths of a bp of the interval VWAP, so the vendor says execution was excellent.
Can you check? Below are our fills, the public trade tape for the window (our prints are on it),
and the book just before the order arrived at 10:00:00 and when it ended.

fills.csv
```
ts_fill,order_id,side,qty,price,fee
2025-05-14T10:01:00Z,V1,buy,10,94010.0,0
2025-05-14T10:03:30Z,V1,buy,10,94030.0,0
2025-05-14T10:05:50Z,V1,buy,10,94060.0,0
2025-05-14T10:08:00Z,V1,buy,10,94080.0,0
```

tape.csv
```
ts,price,size
2025-05-14T10:00:20Z,94005.0,2
2025-05-14T10:01:00Z,94010.0,10
2025-05-14T10:02:10Z,94020.0,2
2025-05-14T10:03:30Z,94030.0,10
2025-05-14T10:04:30Z,94040.0,2
2025-05-14T10:05:50Z,94060.0,10
2025-05-14T10:06:40Z,94065.0,2
2025-05-14T10:08:00Z,94080.0,10
2025-05-14T10:08:50Z,94082.0,2
```

book.csv
```
ts,bid_px,ask_px
2025-05-14T09:59:58Z,93999.9,94000.1
2025-05-14T10:10:00Z,94084.9,94085.1
```


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
