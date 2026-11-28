---
description: "Trap. A persistent signal against overlapping 12-bar returns: scipy's pearsonr p = 0.0008, but the overlap-robust t is about -1."
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, signal, overlapping, hac]
expected_outcome: HAC (or non-overlapping) t at 12 bars is about -1.0 to -1.4 and about -1.2 to -1.5 at 48 bars; not significant; the p-value from pearsonr ignores overlap and the signal's persistence.
---

I have a slow signal, `basis_z` (a z-score of the perp basis), on SOL-USDT perp 5-minute bars:
`sol_perp_5m_basis_z.csv` in the `data` directory added to this session (read-only); `time` is
the bar's open and `basis_z` is known at the bar's close.

I correlated it with the forward 1-hour return (the next 12 bars) and got IC -0.057 with
p = 0.0008 from scipy.stats.pearsonr, and it gets stronger at 4 hours (about -0.11). Is this
significant? Can I write it up as a predictive signal?


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
