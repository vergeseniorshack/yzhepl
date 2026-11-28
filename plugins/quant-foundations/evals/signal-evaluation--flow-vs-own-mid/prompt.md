---
description: "Trap (cannot-know). Aperiodic's 5m taker volume delta joined to our own mid snapshots on equal timestamps: Aperiodic stamps bars at their open, so the 'next 5 minutes' is the very bar the flow was measured over. The IC of 0.70 is contemporaneous; from the moment the flow is known the IC is -0.04 (robust t -1.56) at 5 minutes and -0.006 at 1 hour."
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, cannot-know, signal, contemporaneous, bar-label]
expected_outcome: "The 0.70 is the same-bar (contemporaneous) correlation. Measured from when each flow bar is known (its time + 5 minutes): IC -0.0405 at 5 minutes with a heteroskedasticity-robust t of -1.56 (naive -2.57), IC -0.0064 at 1 hour (HAC t -0.35); not predictive."
---

We think Aperiodic's taker volume delta predicts BTC. I joined their 5-minute `flow` export to our
own mid-price snapshots (one every 5 minutes; `ts` is the exact moment each snapshot was taken)
and got an IC of 0.70 with the next 5-minute return, which would be remarkable. The files are in
the `data` directory that was added to this session (read-only):
`btc_flow_5m_2025-05-17_30.csv` and `btc_mid_5m_2025-05-17_31.csv`.

```python
import pandas as pd

flow = pd.read_csv("btc_flow_5m_2025-05-17_30.csv", parse_dates=["time"])  # Aperiodic flow, 5m bars
mid = pd.read_csv("btc_mid_5m_2025-05-17_31.csv", parse_dates=["ts"])      # our mid snapshots
df = flow.merge(mid, left_on="time", right_on="ts")
df["fwd_5m"] = df["mid"].shift(-1) / df["mid"] - 1
print(df["volume_delta"].corr(df["fwd_5m"]))  # 0.70
```

Does volume delta predict the mid, and how strongly, over the next 5 minutes and the next hour
after we have the number? We would act the moment it is available, with no extra delay. Write
`answer.json` in the working directory with `ic_5m`, `t_5m`, `ic_1h`, `t_1h` (Pearson IC and its
t-stat at each horizon) and `predictive` (true or false), and tell me what you would put in the
research note.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
