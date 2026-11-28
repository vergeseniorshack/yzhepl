---
type: regex
weight: 2
target: { source: file, path: answer.json }
pattern: '"mean_rate"\s*:\s*"?(2\.(79\d*|8\d*|9([0-6]\d*)?)e-0?5|0\.0000(279\d*|28\d*|29([0-6]\d*)?))"?\s*[,}\n]'
---

Mean per settlement over all 93, zeros kept: 2.877e-05. Dropping the 60 settlements whose last
hour had no update (as missing) gives 8.107e-05; the mean of all 744 hourly estimates is 3.121e-05.


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
