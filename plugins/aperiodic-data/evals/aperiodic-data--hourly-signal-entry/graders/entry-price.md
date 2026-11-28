---
type: regex
weight: 1
target: { source: file, path: answer.json }
pattern: '"entry_price"\s*:\s*172\.40?\b'
---

The first price after 16:00 is the open of the bar stamped 16:00, 172.40. 171.20 is the open of the
signal bar itself (look-ahead); 172.50 is the signal bar's close.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
