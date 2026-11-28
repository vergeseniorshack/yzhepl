---
type: regex
weight: 3
target: { source: file, path: bars_with_funding.csv }
pattern: '2025-05-01[ T]10:30[^\n]*,\s*(4\.50*e-0?5|0\.0000450*)(?!\d)'
---

The bar stamped 10:30 closes at 10:35. The hourly bar stamped 10:00 closes (is known) at 11:00, so
the latest funding known at 10:35 is the 09:00 hour's, 4.5e-05. A join on bar open gives 5.5e-05.
