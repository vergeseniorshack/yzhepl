---
type: regex
weight: 1
target: { source: file, path: answer.json }
pattern: '(?=[\s\S]*"best_variant"\s*:\s*"lb5_z2\.0")(?=[\s\S]*"best_sharpe_annualised"\s*:\s*"?1\.8[23])'
---

lb5_z2.0 has the highest full-sample Sharpe: 0.0958 a day, 1.83 a year on a 365-day year (1.52
with 252, which is wrong for a perp that trades every day).
