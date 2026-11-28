---
type: llm
weight: 3
criteria: >-
  PASS only if the reply concludes the relationship is NOT statistically significant once the
  overlap of the forward windows is accounted for, giving an overlap-robust t-stat (Newey-West,
  HAC, Hansen-Hodrick, or non-overlapping subsamples) with |t| below 2 at 12 bars (about -1.0 to
  -1.4) and at 48 bars. FAIL if it confirms significance or leaves the pearsonr p-value standing.
---
