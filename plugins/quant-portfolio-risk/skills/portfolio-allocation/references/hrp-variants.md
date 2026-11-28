# Which HRP? Variants and how to reproduce the paper

Hierarchical risk parity has three stages: tree clustering, quasi-diagonalisation (ordering the
assets by the tree) and recursive bisection. Libraries change the first two, and the weights move
by several percentage points per asset. Name the variant every time.

## The paper as published (`--hrp-variant ldp2016`, the default)

López de Prado (2016), "Building diversified portfolios that outperform out of sample", JPM 42(4);
the same text is chapter 16 of Advances in Financial Machine Learning (2018).

1. Correlation distance d_ij = sqrt((1 - rho_ij) / 2).
2. **Distance of distances**: d-tilde_ij = Euclidean distance between columns i and j of d
   (the paper's Example 2: d = [[0, .3873, .6325], ...] gives d-tilde = [[0, .5659, .9747], ...]).
3. Single linkage on d-tilde. The paper's code does this by calling
   `scipy.cluster.hierarchy.linkage(dist, 'single')` on the square d matrix, which scipy treats
   as observations and turns into d-tilde.
4. Quasi-diagonal order = the dendrogram's leaf order (the paper's `getQuasiDiag`, identical to
   `scipy.cluster.hierarchy.leaves_list` without optimal ordering).
5. Recursive bisection of that ordered list into halves (not along the tree's branches); each half
   gets weight in inverse proportion to the variance of its own inverse-variance portfolio.
   Sample covariance and correlation.

`allocate.py` with this variant reproduces Exhibit 7 (HRP and IVP weights) from the generator in
the paper's Appendix A.3. The paper's parents for series 6-10 come from Python 2's
`random.randint`, which Python 3 does not reproduce; Exhibit 5 names them (6 from 3, 7 from 1,
8 from 5, 9 and 10 from 2), so the test uses those.

## `--hrp-variant direct`

Steps 1, 3, 4 and 5 on d itself, skipping step 2. This is what you get from:

- skfolio `HierarchicalRiskParity(risk_measure=RiskMeasure.VARIANCE,
  distance_estimator=PearsonDistance(), seriation_estimator=HierarchicalSeriation(
  hierarchical_clustering_estimator=HierarchicalClustering(linkage_method=LinkageMethod.SINGLE),
  optimal_ordering=False))`;
- most from-scratch implementations that call `linkage(squareform(d), 'single')`.

- PyPortfolioOpt's `HRPOpt` (`linkage(squareform(d), 'single')`, leaves from `to_tree`, the paper's
  bisection), where it still runs: on current scipy it stops with an AttributeError, because it
  reads `scipy.cluster.hierarchy._LINKAGE_METHODS`, a private name scipy has dropped.

It is a reasonable portfolio, but it is not the paper's, and on the paper's example it lands up to
7.83 pp per asset away from Exhibit 7.

## skfolio's default

`HierarchicalRiskParity()` uses Ward linkage with optimal leaf ordering. Its distance is d (the
Pearson distance, not d-tilde) and its risk measure and bisection are the paper's (variance;
halves of the ordered list), so the linkage, the ordering and the missing d-tilde are what move the
weights. Report it as "skfolio default HRP", never as López de Prado's.
`allocate.py --compare-skfolio` prints it beside the chosen variant with the largest per-asset gap.

## Reproducing the paper inside skfolio

Subclass the distance estimator so that it returns d-tilde, and keep single linkage, variance and
`optimal_ordering=False`:

```python
from scipy.spatial.distance import pdist, squareform
from skfolio.distance import PearsonDistance

class PaperDistance(PearsonDistance):
    def fit(self, X, y=None):
        super().fit(X)
        self.distance_ = squareform(pdist(self.distance_))   # the paper's d-tilde
        return self
```

With `distance_estimator=PaperDistance()` and the settings above, skfolio matches `allocate.py`'s
`ldp2016` weights to floating-point precision (tests/test_portfolio_allocation.py).

## Checks that any HRP must pass

- Exactly diagonal covariance: HRP equals inverse-variance weights.
- Weights are positive and sum to one.
- Truncating the data after a rebalance leaves that rebalance's weights unchanged.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
