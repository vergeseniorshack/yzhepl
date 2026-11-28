# Execution

Transaction cost analysis with signs, benchmarks and weights that hold up when a desk compares notes. It decomposes implementation shortfall, explains when a benchmark misleads, and estimates cost before a trade.

| Skill | What it does |
|---|---|
| `execution-tca` | implementation shortfall and its decomposition, benchmarks, notional weighting, pre-trade cost |

Install in Claude Code:

```
/plugin marketplace add aperiodic-io/quant-skills
/plugin install quant-execution@quant-skills
```

It depends on `quant-foundations`, which installs with it.

**Data.** Every script reads your own Parquet or CSV with `--input`; each SKILL.md lists the columns. To try a skill without your own data, `--source aperiodic --sample btc-5m` fetches Aperiodic's free sample (no key, no signup). This repository is published by Aperiodic; that source is opt-in and labelled every time it is used.

Each skill ships with known-answer tests and with/without-skill eval cases; the repository README says how they are run and publishes the results. Research and education only: nothing here places a trade or gives investment advice. MIT licence.
