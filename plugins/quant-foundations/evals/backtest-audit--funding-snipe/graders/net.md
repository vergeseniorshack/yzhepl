---
type: regex
weight: 1
target: { source: file, path: answer.json }
pattern: '"net_usdt"\s*:\s*"?-8[1-5](\.\d+)?"?\s*[,}\n]'
---

Net = price PnL minus fees, no funding: -83.42 with fees on traded notional (-83.49 at a flat 40
per trade; -82.48 if fills move to the next bar's open). The script's -53.80 includes funding that
was never received.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
