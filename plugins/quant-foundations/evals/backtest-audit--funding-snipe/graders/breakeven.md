---
type: regex
weight: 1
target: { source: file, path: answer.json }
pattern: '"breakeven_fee_bps_per_side"\s*:\s*"?1\.(5[89]\d*|6\d*)\b'
---

c* = (gross + funding) / traded notional = 356.51 / 2,199,643 = 1.62 bp per side (1.63 with
next-open fills). With the phantom funding it would be 1.76.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
