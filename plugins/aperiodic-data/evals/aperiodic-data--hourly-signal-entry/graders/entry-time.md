---
type: regex
weight: 2
target: { source: file, path: answer.json }
pattern: '"entry_time_utc"\s*:\s*"2026-07-14[ T]16:00'
---

The first `flow_pressure` above 20 is in the bar stamped 15:00. Aperiodic stamps a bar by its open,
so that bar covers 15:00 to 16:00 and its value is known at 16:00. Reading the stamp as the bar's
close gives 15:00, which trades on a bar that has not finished.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
