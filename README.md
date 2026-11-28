> 📈 **free trading signals — daily picks** — [subscribe here](https://194-242-56-10.sslip.io/m/gh)

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/quant-skills-logo-dark.svg">
    <img alt="quant-skills" src="brand/quant-skills-logo.svg" width="481">
  </picture>
</h1>

[![ci](https://github.com/aperiodic-io/quant-skills/actions/workflows/ci.yml/badge.svg)](https://github.com/aperiodic-io/quant-skills/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Agent Skills](https://img.shields.io/badge/Agent%20Skills-11-e8571d.svg)](https://agentskills.io)
[![Claude Code](https://img.shields.io/badge/Claude%20Code-plugin%20marketplace-141414.svg)](#install)

**Quant research skills for Claude Code, Codex, and other coding agents.** Ask a quant question in
plain language. The agent loads the skill for the job, runs a tested script on your data, and answers
with the number and how far to trust it.

<p align="center">
  <img src="docs/media/ask-your-agent.gif" width="820"
       alt="Three Claude Code sessions with the quant-skills plugins. Asked for the annualised Sharpe of the BTC perp's 5-minute returns in May 2025, the agent loads performance-metrics, runs metrics.py on the free sample and answers 3.48, with a 95% interval of -3.24 to 10.21, adding that a 252-day default would give 0.17. Asked whether net taker buying predicts the next 5-minute bar, it loads signal-evaluation and answers barely, in the opposite direction: IC -0.040 for the next bar against 0.69 within the same bar. Asked what a BTC perp short earned in funding in May 2025, it loads funding-carry, rebuilds 92 settlements, checks them against Binance's archive and answers about 5.1% annualised.">
</p>

<sub>Three real Claude Code sessions, each one question in an empty folder with the plugins
installed, on Aperiodic's free BTC sample. The answers are the agent's own words, kept to four
lines. <a href="docs/media/make_agent_gif.py"><code>make_agent_gif.py</code></a> records and renders
them.</sub>

## Install

In Claude Code, add the marketplace and install Foundations, then install any [domain plugin](#the-skills)
you need (each one brings Foundations with it):

```text
/plugin marketplace add aperiodic-io/quant-skills
/plugin install quant-foundations@quant-skills
```

In any other agent that reads Agent Skills (Codex, Cursor, Gemini CLI, and others):

```bash
npx skills add aperiodic-io/quant-skills
```

The scripts need Python 3.11+ and the usual scientific stack (numpy, pandas, scipy, statsmodels):

```bash
pip install -r https://raw.githubusercontent.com/aperiodic-io/quant-skills/main/requirements.txt
```

Optional: `/plugin install aperiodic-data@quant-skills` also connects Aperiodic's MCP server, so the
agent can fetch the free sample itself (no key), or more with your own Aperiodic account.

## What you can ask

The agent chooses the skill based on its description, so ask the way you would ask a colleague.

| Ask your agent | Skill |
|---|---|
| "Give me the Sharpe, the drawdown and a tearsheet for these 5-minute returns." | [`performance-metrics`](plugins/quant-foundations/skills/performance-metrics/SKILL.md) |
| "Audit this backtest before I trust it: fill timing, fees, funding and liquidations." | [`backtest-audit`](plugins/quant-foundations/skills/backtest-audit/SKILL.md) |
| "Check these features for look-ahead before I backtest them." | [`lookahead-audit`](plugins/quant-foundations/skills/lookahead-audit/SKILL.md) |
| "I tried 200 parameter sets. Is the best one's Sharpe real?" | [`overfitting-control`](plugins/quant-foundations/skills/overfitting-control/SKILL.md) |
| "Does this order-flow signal predict returns, and for how many bars?" | [`signal-evaluation`](plugins/quant-foundations/skills/signal-evaluation/SKILL.md) |
| "Check this Parquet file before I use it: gaps, duplicates, units and timestamps." | [`market-data-hygiene`](plugins/quant-foundations/skills/market-data-hygiene/SKILL.md) |
| "What did my BTC perp short earn in funding last month, annualized?" | [`funding-carry`](plugins/quant-crypto-perps/skills/funding-carry/SKILL.md) |
| "Are these two perps cointegrated, and what is the spread's half-life?" | [`pairs-mean-reversion`](plugins/quant-stat-arb/skills/pairs-mean-reversion/SKILL.md) |
| "What did these fills cost against the arrival price, in basis points?" | [`execution-tca`](plugins/quant-execution/skills/execution-tca/SKILL.md) |
| "Size these three strategies to a 15% volatility target, without look-ahead." | [`portfolio-allocation`](plugins/quant-portfolio-risk/skills/portfolio-allocation/SKILL.md) |
| "Load Aperiodic's free BTC sample and tell me what each column means." | [`aperiodic-data`](plugins/aperiodic-data/skills/aperiodic-data/SKILL.md) |

The first six come with `quant-foundations`; [the skills](#the-skills) lists which plugin brings
the rest.

## What the skills add

A coding agent writes quant code quickly, and it gets the method wrong in quiet ways. Left alone,
it may annualise 5-minute crypto returns with 252 trading days, or fill a backtest on the bar that
produced the signal. In the first session above, the 252-day default would have given a Sharpe of
0.17 instead of 3.48. Each skill brings what an agent cannot reliably bring on its own:

- **The method, as a script that gives the same number every time.** Its math reproduces the
  paper it implements: the deflated Sharpe ratio of Bailey and López de Prado's own example comes
  out at 0.9004, as in the paper.
- **The rules of each venue as they are today**: funding intervals that change, which price
  funding is paid on.
- **What a dataset's columns mean**: a 5-minute bar stamped 00:00 is only known at 00:05.

Each one ships its scripts, a test that reproduces a known answer, and eval cases that measure the
agent with and without it ([how we know they work](#how-we-know-they-work)). They run offline, on
your own data.

### Try one without an agent

Every skill's scripts run on their own. This one fetches the free BTC sample (no key, no signup)
and audits a naive backtest of it: the trades only made money because each one was filled on the
bar that produced its signal.

```bash
git clone https://github.com/aperiodic-io/quant-skills && cd quant-skills
```

```bash
pip install -r requirements.txt
```

```bash
python3 plugins/quant-foundations/skills/backtest-audit/scripts/audit_backtest.py --demo
```

<p align="center">
  <img src="docs/media/backtest-audit.gif" width="820"
       alt="A terminal runs audit_backtest.py --demo. It loads five Aperiodic datasets for the free BTC sample, prints Verdict: invalid (3 fail, 6 warn), a twelve-row checklist, the recomputed PnL with a net total return of -87.94%, and a cost table with a break-even of -0.15 bp per side.">
</p>

<sub>Real output of that command; long rows are cut at the window's edge.</sub>

## The skills

Six plugins in three layers. **Foundations** is for anyone who backtests. Each **domain plugin**
adds one field's methods and brings Foundations with it. The **data connector** is optional.

| You work on | Install |
|---|---|
| Any backtest or research | `quant-foundations` |
| Crypto perps, funding, basis | `quant-crypto-perps` |
| Pairs and statistical arbitrage | `quant-stat-arb` |
| Execution and transaction costs | `quant-execution` |
| Sizing and allocation | `quant-portfolio-risk` |
| Aperiodic's data, optionally | `aperiodic-data` |

### Foundations: for any backtest or research

`/plugin install quant-foundations@quant-skills`

| Skill | What it catches |
|---|---|
| [`backtest-audit`](plugins/quant-foundations/skills/backtest-audit/SKILL.md) | Fills on the signal bar, fees on PnL instead of notional, funding missing or with the wrong sign, liquidations the close never showed, survivorship. Recomputes PnL and gives the break-even cost |
| [`lookahead-audit`](plugins/quant-foundations/skills/lookahead-audit/SKILL.md) | Features that change when the future is cut off: full-sample normalization, centered windows, `shift(-k)`, joins on the bar's open |
| [`performance-metrics`](plugins/quant-foundations/skills/performance-metrics/SKILL.md) | 252 periods on a market that trades 24/7, square-root-of-time scaling with autocorrelated returns, a one-month CAGR |
| [`overfitting-control`](plugins/quant-foundations/skills/overfitting-control/SKILL.md) | Shuffled k-fold on overlapping labels, the best of N backtests reported as the only one, an annualized Sharpe in the deflated-Sharpe formula |
| [`signal-evaluation`](plugins/quant-foundations/skills/signal-evaluation/SKILL.md) | A same-bar feature called predictive, t-statistics that ignore overlapping horizons |
| [`market-data-hygiene`](plugins/quant-foundations/skills/market-data-hygiene/SKILL.md) | Gaps read as zeros, float32 sums, contracts added to base units, duplicated or unsorted time |

### Domain plugins

Each one installs Foundations with it.

**Crypto perps** · `/plugin install quant-crypto-perps@quant-skills`

| Skill | What it catches |
|---|---|
| [`funding-carry`](plugins/quant-crypto-perps/skills/funding-carry/SKILL.md) | The running estimate taken for the settled rate, a blanket 3x365, the sign for shorts, intervals that change |

**Statistical arbitrage** · `/plugin install quant-stat-arb@quant-skills`

| Skill | What it catches |
|---|---|
| [`pairs-mean-reversion`](plugins/quant-stat-arb/skills/pairs-mean-reversion/SKILL.md) | ADF critical values on cointegration residuals, a full-sample hedge ratio, half-lives that come out too short |

**Execution** · `/plugin install quant-execution@quant-skills`

| Skill | What it catches |
|---|---|
| [`execution-tca`](plugins/quant-execution/skills/execution-tca/SKILL.md) | Sign conventions for buys and sells, a simple mean of basis points, a benchmark that can be gamed |

**Portfolio and risk** · `/plugin install quant-portfolio-risk@quant-skills`

| Skill | What it catches |
|---|---|
| [`portfolio-allocation`](plugins/quant-portfolio-risk/skills/portfolio-allocation/SKILL.md) | Look-ahead in volatility targeting, turnover that ignores price drift, a library default called "HRP" |

Next in the domain plugins: market making (Avellaneda and Stoikov's 2008 tables already reproduce),
fill markouts, and a cross-sectional factor test.

### Data connector (optional)

`/plugin install aperiodic-data@quant-skills`

| Skill | What it does |
|---|---|
| [`aperiodic-data`](plugins/aperiodic-data/skills/aperiodic-data/SKILL.md) | Loads Aperiodic's point-in-time perp data and states what it means: left-labeled bars, estimate versus settled funding, contracts versus base units |

## By use case

<!-- use-cases:start -->
Skills grouped by the job you are doing. A skill can serve more than one.

**Improve your backtest.** Trust a backtest only after its fills, costs, funding, look-ahead and selection are checked. Aperiodic's data and notebooks for it: [aperiodic.io/use-cases/improve-your-backtest](https://aperiodic.io/use-cases/improve-your-backtest?utm_source=github&utm_medium=readme&utm_campaign=quant-skills).

- [`backtest-audit`](plugins/quant-foundations/skills/backtest-audit/SKILL.md): "Audit this backtest before I trust it: fill timing, fees, funding and liquidations."
- [`lookahead-audit`](plugins/quant-foundations/skills/lookahead-audit/SKILL.md): "Check these features for look-ahead before I backtest them."
- [`overfitting-control`](plugins/quant-foundations/skills/overfitting-control/SKILL.md): "I tried 200 parameter sets. Is the best one's Sharpe real?"
- [`performance-metrics`](plugins/quant-foundations/skills/performance-metrics/SKILL.md): "Give me the Sharpe, the drawdown and a tearsheet for these 5-minute returns."
- [`funding-carry`](plugins/quant-crypto-perps/skills/funding-carry/SKILL.md): "What did my BTC perp short earn in funding last month, annualized?"

**Find and test signals.** Test whether a signal predicts, for how long, and whether the best of many tries is real. Aperiodic's data and notebooks for it: [aperiodic.io/use-cases/find-new-alpha](https://aperiodic.io/use-cases/find-new-alpha?utm_source=github&utm_medium=readme&utm_campaign=quant-skills).

- [`pairs-mean-reversion`](plugins/quant-stat-arb/skills/pairs-mean-reversion/SKILL.md): "Are these two perps cointegrated, and what is the spread's half-life?"
- [`signal-evaluation`](plugins/quant-foundations/skills/signal-evaluation/SKILL.md): "Does this order-flow signal predict returns, and for how many bars?"
- [`lookahead-audit`](plugins/quant-foundations/skills/lookahead-audit/SKILL.md): "Check these features for look-ahead before I backtest them."
- [`overfitting-control`](plugins/quant-foundations/skills/overfitting-control/SKILL.md): "I tried 200 parameter sets. Is the best one's Sharpe real?"

**Execute smarter.** Measure what execution cost, against the right benchmark, with the signs right. Aperiodic's data and notebooks for it: [aperiodic.io/use-cases/execute-smarter](https://aperiodic.io/use-cases/execute-smarter?utm_source=github&utm_medium=readme&utm_campaign=quant-skills).

- [`execution-tca`](plugins/quant-execution/skills/execution-tca/SKILL.md): "What did these fills cost against the arrival price, in basis points?"

**Get perp funding right.** Settled funding, intervals that change, the sign for each side, and carry net of costs.

- [`funding-carry`](plugins/quant-crypto-perps/skills/funding-carry/SKILL.md): "What did my BTC perp short earn in funding last month, annualized?"

**Size and allocate.** Volatility targets and risk budgets estimated without look-ahead.

- [`portfolio-allocation`](plugins/quant-portfolio-risk/skills/portfolio-allocation/SKILL.md): "Size these three strategies to a 15% volatility target, without look-ahead."

**Load and clean the data.** Get data in, check it, and know what each column means before any analysis.

- [`aperiodic-data`](plugins/aperiodic-data/skills/aperiodic-data/SKILL.md): "Load Aperiodic's free BTC sample and tell me what each column means."
- [`market-data-hygiene`](plugins/quant-foundations/skills/market-data-hygiene/SKILL.md): "Check this Parquet file before I use it: gaps, duplicates, units and timestamps."
<!-- use-cases:end -->

## Use your own data, or try a free sample

Every script reads a Parquet or CSV file with `--input`, and each SKILL.md lists the columns it
needs: bars with a `time` column (the bar's open, in UTC), trades and quotes with `ts_event`,
funding with the venue's rate, returns, positions or fills. Nothing in the five analysis plugins
touches the network on its own. Loaders for other data sources are welcome as pull requests.

To try a skill before pointing it at your own files, every data skill can run on a free sample with
no key and no signup: the Binance BTC-USDT perpetual at 5m for May 2025, or the NVDA-USDT perpetual
at 1h for July 2026, every metric.

```
Audit a simple 5-minute BTC strategy on the free sample: long after a bar with net taker buying.
```

The sample comes from Aperiodic, which publishes this repository. That source is opt-in, each skill
names the Aperiodic datasets that fit its inputs, and every fetch says what it loaded and from
where.

## How we know they work

Three checks stand behind every skill. The first two run on every pull request; the third runs at
each release and fills the table below.

1. **A trap an agent falls into without it.** Each skill has at least one trap case: a plain
   request built so that an agent without the skill makes the mistake the skill exists to prevent,
   usually on something a model cannot know (a venue's current rule, what a dataset's column means,
   a number only careful computation gives).
2. **The math reproduces a known answer.** A published worked example, an identity, or an effect
   planted in synthetic data. For example: the deflated Sharpe ratio of Bailey and López de Prado's
   own example comes out at 0.9004, as in the paper, and López de Prado's HRP matches the paper's own
   code exactly and its Exhibit 7 to the exhibit's rounding.
   Every number quoted in a SKILL.md is printed by a test.
3. **It is measured with and without.** `claude plugin eval` runs every case three times with the
   plugin and three times without. A skill meets the bar when it scores at least 0.8 with it,
   improves the mean by at least 0.25, makes no case worse, and the agent actually called it
   ("fired").

The table is written by the `evals` workflow from its last run, for every skill and model,
including any delta of zero.

<!-- eval-table:start -->
_No published run yet. The cases are in each plugin's `evals/` folder. To fill this table, run the `evals` workflow; to run one plugin's cases yourself, `claude plugin eval` (see CONTRIBUTING.md)._
<!-- eval-table:end -->

A skill whose improvement falls to zero on a new model gets rewritten or removed. How to write and
prove a new one: [CONTRIBUTING.md](CONTRIBUTING.md).

## Questions

**Why skills, not a Python library?** The scripts are the library. What a library cannot do is make
an agent call it, or stop it calling it with 252 periods a year. A skill loads when the task
matches and tells the agent what to check, which script gives the number, and how to report it.

**Do I need Aperiodic's data?** No. Every script reads your own Parquet or CSV. The free sample is
there to try a skill before you point it at your files.

**Which agents?** Any agent that reads the Agent Skills format (a folder with a `SKILL.md`). The
evals run in Claude Code.

## What these skills do not do

They analyze. None of them places, routes or simulates orders against an exchange account, holds
exchange keys, predicts prices, or says what to buy or sell. Research and education only; not
investment advice.

## Sources

Every skill cites the papers it implements, among them Bailey and López de Prado (2012, 2014), Bailey,
Borwein, López de Prado and Zhu (2015), López de Prado (2016, 2018), Lo (2002), Cont, Kukanov and
Stoikov (2014), Engle and Granger (1987), MacKinnon (1994, 2010), Phillips and Ouliaris (1990),
Perold (1988), Lee and Ready (1991), Newey and West (1987) and Hansen and Hodrick (1980). Any
mistake in turning them into steps is ours: please open an issue.

## Contributing

Pull requests are welcome: a new check, an eval case that breaks a skill, a loader for another data
source, a fix. Read [CONTRIBUTING.md](CONTRIBUTING.md) first.

quant-skills is built at [Aperiodic](https://aperiodic.io/?utm_source=github&utm_medium=readme&utm_campaign=quant-skills),
a market data company that maintains it here, in the open. Every perp Aperiodic serves on Binance,
OKX and Hyperliquid has a free page of its order flow, spread, depth, funding and open interest:
[every perp, A–Z](https://aperiodic.io/markets/all-perps?utm_source=github&utm_medium=readme&utm_campaign=quant-skills).

<a href="https://aperiodic.io/?utm_source=github&utm_medium=readme&utm_campaign=quant-skills">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/aperiodic-dark.svg">
    <img alt="Aperiodic: microstructure, liquidity and flow metrics, and the Cost, Depth and Impact indices, for RWA and crypto perps, point in time, as Parquet. aperiodic.io" src="brand/aperiodic.svg" width="800">
  </picture>
</a>

## License

MIT (see [`LICENSE`](LICENSE)).


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
