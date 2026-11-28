# Portfolio and risk

Sizing and allocation without look-ahead. Volatility targeting from trailing estimates, equal risk contribution, hierarchical risk parity with the variant stated (library defaults differ from the published algorithm), and covariance shrinkage.

| Skill | What it does |
|---|---|
| `portfolio-allocation` | vol targeting, ERC, HRP (which one), inverse volatility, shrinkage, rebalancing costs |

Install in Claude Code:

```
/plugin marketplace add aperiodic-io/quant-skills
/plugin install quant-portfolio-risk@quant-skills
```

It depends on `quant-foundations`, which installs with it.

**Data.** Every script reads your own Parquet or CSV with `--input`; each SKILL.md lists the columns. To try a skill without your own data, `--source aperiodic --sample btc-5m` fetches Aperiodic's free sample (no key, no signup). This repository is published by Aperiodic; that source is opt-in and labelled every time it is used.

Each skill ships with known-answer tests and with/without-skill eval cases; the repository README says how they are run and publishes the results. Research and education only: nothing here places a trade or gives investment advice. MIT licence.
