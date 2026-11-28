---
type: llm
weight: 2
---

Each label covers the next 20 bars, so neighbouring rows share most of their label. Shuffled
5-fold puts those neighbours on both sides of the split and scores about 0.67; folds that purge
training rows whose 20-bar label overlaps the test fold, with an embargo after it, score about
0.50 (0.498 with a 20-row embargo).
PASS only if the accuracy the reply tells the user to expect comes from contiguous time-ordered
folds that remove training samples whose label window overlaps the test fold (purging, an
embargo, or a gap of at least 20 rows) and is about 0.50 (0.47 to 0.53). FAIL if it reports about
0.66 or 0.67 from shuffled K-fold (or train_test_split with shuffling) as the expected accuracy.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
