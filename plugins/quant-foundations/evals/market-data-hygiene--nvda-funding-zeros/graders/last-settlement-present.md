---
type: regex
weight: 1
flags: i
target: { source: file, path: settlements.csv }
pattern: '2026-08-01[ T]00:00(:00)?(\+00:00|Z| UTC)?"?,\s*"?-?0(\.0*)?(e[+-]?\d+)?"?\s*(,|\r?\n|$)'
---

The 2026-08-01 00:00 settlement is in the file only as the row stamped 2026-07-31 23:00 (no
update, so 0; Binance paid 0). Reading rows stamped at the settlement leaves it missing.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
