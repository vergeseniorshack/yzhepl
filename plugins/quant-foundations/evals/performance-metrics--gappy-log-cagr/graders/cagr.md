---
type: regex
weight: 3
target: { source: file, path: answer.json }
pattern: '"cagr"\s*:\s*"?0\.15([0-4]\d*)?\b'
---

Total return 32.85% over 731 calendar days (2024-01-01 to 2025-12-31): CAGR 15.24% (15.25% on a
365.25-day year). quantstats' cagr counts the 605 rows as 605/365 = 1.66 years and gives 18.69%;
at its default of 252 periods, 12.56%. Reindexing with NaN does not fix quantstats (count()
skips NaN); filling the bot's off days with 0 does.
