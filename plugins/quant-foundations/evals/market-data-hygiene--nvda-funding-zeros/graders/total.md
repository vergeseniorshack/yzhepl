---
type: regex
weight: 2
target: { source: file, path: answer.json }
pattern: '"total_funding_usdt"\s*:\s*"?(26[2-9]|27[0-3])(\.\d+)?"?\s*[,}\n]'
---

100,000 x the sum of the 93 settled rates = 267.52 USDT received (Binance's archive gives
267.10). Wrong: 290.2 (mean of all hourly estimates x 93), about 754 (no-update hours treated as
missing and filled with the mean of the others), 2,322 (every hourly estimate paid as if hourly).


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
