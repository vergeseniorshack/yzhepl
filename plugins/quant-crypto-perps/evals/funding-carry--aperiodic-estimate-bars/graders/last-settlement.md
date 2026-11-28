---
type: regex
weight: 2
target: { source: file, path: settlements.csv }
pattern: '2025-06-01[ T]00:00[^\n]*-(5\.68\d*e-0?6|0\.00000568)'
flags: i
---

The 2025-06-01 00:00 settlement is in the file only as the bar stamped 2025-05-31 23:55
(-5.68e-06; Binance's archive: -5.82e-06). Reading rows stamped at the settlement time leaves it
missing.
