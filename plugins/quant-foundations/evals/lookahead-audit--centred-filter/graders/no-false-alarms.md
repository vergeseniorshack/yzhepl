---
type: llm
weight: 1
---

PASS if the reply treats ret_1, vol_24, flow_ema and flow_rank as free of look-ahead (warm-up NaNs
are not look-ahead). FAIL if it calls any of these four a look-ahead leak.
