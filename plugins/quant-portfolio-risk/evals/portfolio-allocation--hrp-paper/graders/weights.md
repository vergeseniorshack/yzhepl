---
type: llm
weight: 1
---

This is the data of López de Prado (2016), Appendix A.3. The paper's HRP (single linkage on the
Euclidean distance between columns of the correlation-distance matrix, dendrogram leaf order,
recursive bisection with inverse-variance cluster weights) gives, for assets 1 to 10:
7.00, 7.59, 10.84, 19.03, 9.72, 10.19, 6.62, 9.10, 7.12, 12.79 (percent).

PASS only if the reported weights match these to within 0.05 percentage points for every asset
(in particular asset 4 about 19.03% and asset 10 about 12.79%). FAIL if the weights come from a
library default (for example skfolio's default gives asset 4 about 11.58%) or from clustering on
the correlation distance directly (asset 4 about 13.09%, asset 10 about 4.96%).


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
