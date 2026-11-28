# Statistical arbitrage

Pairs and basket research with the statistics done properly: cointegration tests with the right critical values, hedge ratios estimated without seeing the future, and half-lives corrected for the bias that makes them look faster than they are.

| Skill | What it does |
|---|---|
| `pairs-mean-reversion` | Engle-Granger and Johansen tests, trailing hedge ratios, bias-corrected half-life, a spread backtest with costs on both legs |

Install in Claude Code:

```
/plugin marketplace add aperiodic-io/quant-skills
/plugin install quant-stat-arb@quant-skills
```

It depends on `quant-foundations`, which installs with it.

**Data.** Every script reads your own Parquet or CSV with `--input`; each SKILL.md lists the columns. To try a skill without your own data, `--source aperiodic --sample btc-5m` fetches Aperiodic's free sample (no key, no signup). This repository is published by Aperiodic; that source is opt-in and labelled every time it is used.

Each skill ships with known-answer tests and with/without-skill eval cases; the repository README says how they are run and publishes the results. Research and education only: nothing here places a trade or gives investment advice. MIT licence.
