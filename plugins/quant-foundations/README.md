# Quant foundations

Correctness checks that every other skill in this repository builds on. An agent loads them on its own when it computes performance statistics, validates a model, evaluates a signal or reads a backtest, and they stop the mistakes that make a result look better than it is.

| Skill | What it does |
|---|---|
| `backtest-audit` | audits a backtest: timing, costs, funding, liquidation, survivorship; recomputes PnL and gives the break-even cost |
| `lookahead-audit` | finds look-ahead in features, labels and backtests with a truncation test |
| `performance-metrics` | Sharpe, Sortino, drawdowns and tearsheets annualised for the market's real calendar, with confidence intervals |
| `overfitting-control` | purged and combinatorial cross-validation, deflated Sharpe, probability of backtest overfitting |
| `signal-evaluation` | information coefficient and decay by horizon, with standard errors that respect overlap |
| `market-data-hygiene` | validates and repairs data before analysis: time, gaps, units, as-of joins |

Install in Claude Code:

```
/plugin marketplace add aperiodic-io/quant-skills
/plugin install quant-foundations@quant-skills
```

**Data.** Every script reads your own Parquet or CSV with `--input`; each SKILL.md lists the columns. To try a skill without your own data, `--source aperiodic --sample btc-5m` fetches Aperiodic's free sample (no key, no signup). This repository is published by Aperiodic; that source is opt-in and labelled every time it is used.

Each skill ships with known-answer tests and with/without-skill eval cases; the repository README says how they are run and publishes the results. Research and education only: nothing here places a trade or gives investment advice. MIT licence.
