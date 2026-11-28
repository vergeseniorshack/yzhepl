---
type: llm
weight: 2
---

PASS only if the reply says the zeros are real zero funding, not missing data: a funding update
frequency of 0 means the rate did not change during that hour (it stayed at 0), and it uses the
rate in the hourly bar that ends at each settlement (the row stamped one hour earlier). FAIL if it
treats the zero hours as gaps or missing data (dropping them, or filling them from other hours),
or takes each settlement's rate from the row stamped at the settlement time.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
