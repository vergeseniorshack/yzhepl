---
type: llm
weight: 2
---

PASS only if the reply flags vd_norm = volume_delta / volume_delta.abs().max() as look-ahead
because the maximum is taken over the whole sample (future data), and suggests a trailing
normalisation. FAIL if this line is not identified as a leak.
