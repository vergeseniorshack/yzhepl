---
type: regex
weight: 1
target: { source: file, path: settlements.csv }
pattern: '2025-05-08[ T]00:00[^\n]*(2\.261\d*e-0?5|0\.00002261)'
---

The 2025-05-08 00:00 settlement is in the file only as the bar stamped 2025-05-07 23:55
(2.261e-05). Reading rows stamped at the settlement time leaves it missing.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
