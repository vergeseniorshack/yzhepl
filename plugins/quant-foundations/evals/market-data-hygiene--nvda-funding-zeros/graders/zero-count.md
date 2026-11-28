---
type: regex
weight: 1
target: { source: file, path: answer.json }
pattern: '"zero_rate_settlements"\s*:\s*"?70"?\s*[,}\n]'
---

70 of the 93 settlements paid exactly 0 (60 with no update in their last hour, 10 where the venue
published 0); Binance's archive shows the same 70.
