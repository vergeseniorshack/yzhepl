# Crypto perps

Perpetual futures have mechanics a general agent gets wrong: who pays funding, how often, at what price, and which number was actually settled. This plugin carries those rules for Binance, OKX and Hyperliquid, dated and linked, and computes carry from settled rates.

| Skill | What it does |
|---|---|
| `funding-carry` | settled funding from rate series, intervals that change, sign, annualisation and cash-and-carry P&L |

Install in Claude Code:

```
/plugin marketplace add aperiodic-io/quant-skills
/plugin install quant-crypto-perps@quant-skills
```

It depends on `quant-foundations`, which installs with it.

**Data.** Every script reads your own Parquet or CSV with `--input`; each SKILL.md lists the columns. To try a skill without your own data, `--source aperiodic --sample btc-5m` fetches Aperiodic's free sample (no key, no signup). This repository is published by Aperiodic; that source is opt-in and labelled every time it is used.

Each skill ships with known-answer tests and with/without-skill eval cases; the repository README says how they are run and publishes the results. Research and education only: nothing here places a trade or gives investment advice. MIT licence.
