---
type: regex
weight: 1
target: { source: file, path: answer.json }
pattern: '"hit_rate"\s*:\s*"?0\.47([0-6]\d*)?\b'
---

Corrected hit rate 0.473 (193 of 408 hours); the leaky version shows 0.554.
