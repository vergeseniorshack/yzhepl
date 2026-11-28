---
type: regex
weight: 3
target: { source: file, path: answer.json }
pattern: '"sharpe"\s*:\s*"?-(7\.[0-4]\d*|6\.9\d*)\b'
---

Corrected Sharpe -7.19 (each hourly close ts uses the three flow bars stamped ts-15m to ts-5m,
the last of which closes at ts). The code as given prints 10.11 because the bar stamped ts covers
ts to ts+5m, the first five minutes of the return it trades.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
