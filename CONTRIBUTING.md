# Contributing

This repository ships only skills that are shown to work. A skill gets in when an agent without
it gets a quant task wrong in a way that costs money or credibility, the skill fixes that, and we
can show both in a test. Everything below follows from that.

## What a good skill is

- **It holds what the agent lacks, and nothing else.** The model knows what a Sharpe ratio is. It
  does not reliably annualise one correctly for a market that trades 24/7, notice that a bar
  stamped 00:00 only closes at 00:05, or remember that a perp pays funding. Write the corrections,
  not the textbook. Ask of every paragraph: would the agent get this wrong without it?
- **One job, one default.** Pick one method and one library, say why, and give one escape hatch.
  A menu of five estimators makes the agent pick at random.
- **A procedure, then the gotchas.** The steps in the order a careful researcher does them, then
  a "Gotchas" section with the concrete mistakes. Gotchas stay in SKILL.md, not in a reference.
- **Fragile steps are scripts.** If the agent would re-derive the same 40 lines every time, or a
  formula has a known-answer, ship it in `scripts/` and say "run exactly this". Scripts take a
  file path and flags, print what they did, fail with a message that says what to fix, and run
  offline.
- **The source is cited.** A method from a paper names the paper, its authors and year, and links
  it (SSRN, arXiv or the DOI). If the skill departs from the paper, it says where and why.
- **It never trades and never advises.** No skill places, routes or simulates live orders against
  an exchange account, and none says what to buy or sell.

## Data: Aperiodic is labelled, and your own data always works

This repository is published by Aperiodic, a market-data company. Some skills use Aperiodic data
for their worked examples, because its free sample runs with no key and no signup. The rules:

1. Every script reads **your own data** through `--input <file.parquet|file.csv>` with the columns
   the SKILL.md lists. That is the main path, not a fallback.
2. Where a skill can fetch Aperiodic data, it is a named, opt-in source (`--source aperiodic`),
   and SKILL.md says so in its "Data" section in plain words, with the exact dataset.
3. No skill sends anything anywhere unless you ask it to fetch data. No telemetry. No upsell
   skill, no "always load this" description, no sign-up prompt in a skill's instructions.
4. Pull requests that add another vendor's or exchange's loader are welcome on the same terms.

`tools/check.py` fails a skill that mentions Aperiodic without saying so in SKILL.md and without
saying how to use your own data.

## Layout

```
plugins/<group>/                     one plugin = one group of skills = one directory listing
  .claude-plugin/plugin.json
  README.md  LICENSE                 each plugin folder is self-contained
  skills/<skill-name>/
    SKILL.md                         spec frontmatter only: name, description (+ license,
                                     compatibility, metadata, allowed-tools if needed)
    scripts/*.py                     small, readable, offline; no keys
    references/*.md                  loaded on demand, one level deep
  evals/<skill-name>--<case>/        claude plugin eval cases: prompt.md + graders/*.md
tests/test_<skill_name>*.py          known-answer tests for every script
tests/fixtures/                      data fixtures (parquet lives here, never in a plugin)
tools/check.py                       gate G0
tools/shared/qsio.py                 the data layer; tools/sync_shared.py copies it into each skill
```

## Frontmatter

```yaml
---
name: backtest-validity            # equals the folder name; a-z, 0-9, hyphens; no "claude"
description: >-                    # third person; what it does, then "Use when ..."; under 500 chars
  Audits a backtest for look-ahead, survivorship, missing costs and funding, and overfit
  selection, and says which numbers to distrust. Use when someone shares a backtest, an equity
  curve or a Sharpe ratio, or asks whether a strategy result is real.
license: MIT
metadata:                          # read by tools/build_index.py into skills.json and the README
  use-cases: improve-your-backtest # one or more ids from USE_CASES in tools/build_index.py
  aperiodic-datasets: ohlcv funding derivative_price l1_liquidity slippage   # optional
  example-prompt: "Audit this backtest before I trust it: fill timing, fees, funding and liquidations."
---
```

Use only these keys. After changing a skill's frontmatter, run `python3 tools/build_index.py`:
`skills.json` and the README's "By use case" section are generated from it, and G0 fails when they
are stale. claude.ai rejects any other key with a hard error, and the repository has
to install everywhere.

## The gates

| Gate | When | What passes |
|---|---|---|
| **G0 static** | every PR, free | `python3 tools/check.py`, `ruff check --select F,E9 .` and `claude plugin validate --strict` (the marketplace and each plugin) pass. check.py also fails a script its SKILL.md never names, a SKILL.md that names a missing script, an eval case without a `skill-fired` grader, and a plugin.json that drifts from marketplace.json |
| **G1 known answers** | every PR, free | `pytest tests` passes, on the pinned set (`requirements-test.txt`) and at the lower bounds of `requirements.txt`. Every script is tested on a fixture with a planted effect (a leaked future bar must be flagged; the deflated Sharpe must match the paper's worked example). Every number shown in a SKILL.md is printed by a test |
| **G2 triggers** | weekly | the skill loads for at least 8 prompts that need it and stays out of at least 8 near misses ("compute a Sharpe ratio" should not load the deflated-Sharpe skill) |
| **G3 with and without** | each release, each new model | The `evals` workflow (Actions > evals > Run workflow) runs every case three times with the plugin and three without, on each model, and rebuilds the README's table (`tools/eval_table.py`). A skill ships when it scores at least 0.8 with, improves the mean by at least 0.25, makes no case worse, and was actually called in the runs with the plugin (the table counts them as "fired"). At least one case per skill is a trap on something the model cannot know: a venue's current rule, what a dataset's columns mean, or an exact number only careful computation gives |
| **G4 models** | each release | G3 on the small and the large model as well; the README reports each |
| **G5 a quant reads it** | each release | a person checks each skill's output against the fixture's known answer and signs the changelog |

A skill whose improvement falls to zero on a new model is rewritten or retired. We publish the
G3 numbers per skill in the README, the good and the bad.

## Writing an eval case

```
plugins/<group>/evals/<skill-name>--<case>/
  prompt.md          frontmatter: max_turns, allowed_tools, tags; then the user's request
  graders/*.md       regex / file_exists / tool_used / llm (keep llm graders short and specific)
```

Write the trap first: run the prompt without the skill, see what the agent gets wrong, and grade
for exactly that. A case that passes with and without the skill tells us nothing about the skill.

Run one plugin's suite locally (as a normal user, not root: under root the eval sandbox gives
the agent's shell a read-only working directory; on Linux install bubblewrap and socat first):

```bash
claude plugin eval plugins/<group> --case '<skill-name>--*' --runs 3 --no-publish \
  --trust-plugin --allow-tools Bash Write Edit
```

The strongest models already know the textbook: the 365-day year for crypto, the deflated Sharpe,
Binance's `m` flag. A trap built on those passes without the skill and measures nothing. Build it on
what the model cannot know, and prove the expected answer in `tests/test_<skill>_eval_answers.py`.

## Pull requests

- One skill per PR, with its tests and evals.
- Say which mistake the skill fixes and paste the without-skill transcript line that shows it.
- No numbers in prose that a test does not print.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
