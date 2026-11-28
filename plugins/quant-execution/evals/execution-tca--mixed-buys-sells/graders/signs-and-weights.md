---
type: llm
weight: 2
---

Correct answer (implementation shortfall vs the decision mid, positive = cost, in bps of target
x decision mid): A (buy) about 7.4, B (sell) about 15.7, C (sell, 12 of 15 filled) about 11.0
including an opportunity cost on the 3 unfilled BTC of about 1.7 bps marked from the arrival mid
(delay then about 2.1 on all 15), or about 2.1 bps marked from the decision mid as Perold and
Kissell do (delay then about 1.7 on the 12 filled); either split is right, C's total is the same.
Overall, notional-weighted: about 9.1 bps (about 3,093 USDT). The simple mean of the three order
bps (about 11.4) is not the overall cost.

PASS only if (a) both sells B and C are reported as positive costs of roughly those sizes,
(b) the overall figure is notional-weighted, about 9.1 bps, and (c) C's unfilled 3 BTC are
charged as opportunity cost. FAIL if any sell is shown as a gain or negative cost, if the overall
number is a plain average of per-order bps, or if the unfilled quantity is ignored.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
