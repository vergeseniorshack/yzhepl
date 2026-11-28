#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Cross-validation for time series whose labels overlap: purged and embargoed K-fold, and CPCV.

    python purged_cv.py --demo                       # shuffled vs purged K-fold on a pure random walk
    python purged_cv.py --input samples.parquet --features f1,f2,f3 --label y --horizon 20 --compare-shuffled
    python purged_cv.py --input samples.parquet --features f1,f2 --label y --t1-col label_end
    python purged_cv.py --input samples.parquet --features f1,f2 --label y --horizon 20 --cpcv --folds 6 --test-folds 2
    python purged_cv.py --input samples.parquet --horizon 20 --splits-only --json folds.json

In your own code (scikit-learn splitter API):

    from purged_cv import PurgedKFold
    cv = PurgedKFold(n_splits=5, t1=t1, embargo=20)  # t1[i]: the row where sample i's label ends,
                                                     # or end times with t0= (or indexed by start time)
    cross_val_score(model, X, y, cv=cv)              # never KFold(shuffle=True) on overlapping labels

Rows must be in time order. Sample i's label spans [t0[i], t1[i]] (t0 defaults to the row itself;
--horizon h means t1 = t0 + h rows). For each contiguous test fold, a training sample is PURGED if
its label span overlaps the test fold's span, and the EMBARGO drops the next `embargo` rows after
the last row the test labels reach (features built on rolling windows stay correlated). Lopez de
Prado (2018), ch. 7. CPCV (ch. 12) uses skfolio's CombinatorialPurgedCV with the purge set to the
longest label span in rows.
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd

import qsio


def _times(v) -> np.ndarray:
    """Row numbers stay integers; timestamps (tz-aware or not) become naive UTC datetime64."""
    a = np.asarray(v)
    if a.dtype.kind in "iuf":
        return a
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(v), utc=True)).tz_localize(None).to_numpy()


class PurgedKFold:
    """Contiguous K-fold with purging and an embargo. t0, t1: label start and end per sample, as row
    numbers or timestamps (same type), sorted by t0. embargo: rows dropped after the test labels end."""

    def __init__(self, n_splits: int = 5, t1=None, t0=None, embargo: int = 0):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if t1 is None:
            raise ValueError("t1 (where each label ends) is required: overlapping labels are the point")
        self.n_splits, self.embargo = n_splits, int(embargo)
        if t0 is None and isinstance(t1, pd.Series) and isinstance(t1.index, pd.DatetimeIndex):
            t0 = t1.index  # the AFML convention: t1 is a Series of label ends indexed by label start
        self.t1 = _times(t1)
        self.t0 = np.arange(len(self.t1)) if t0 is None else _times(t0)
        if self.t1.dtype.kind != self.t0.dtype.kind and "M" in (self.t1.dtype.kind, self.t0.dtype.kind):
            raise ValueError("t1 holds times but t0 is row numbers (or the other way round): pass t0, "
                             "the label start times, or t1 as a Series indexed by them")
        for name, v in (("t1", self.t1), ("t0", self.t0)):
            missing = int(pd.isna(v).sum())
            if missing:  # NaN / NaT compares False, so such a label would never be purged
                raise ValueError(f"{missing} samples have no {name} (NaN/NaT): drop the rows whose "
                                 "label is not known yet")
        if len(self.t0) != len(self.t1):
            raise ValueError("t0 and t1 must have the same length")
        if (self.t0[1:] < self.t0[:-1]).any():
            raise ValueError("samples must be sorted by t0 (time order)")
        if (self.t1 < self.t0).any():
            raise ValueError("a label ends before it starts (t1 < t0)")
        if self.embargo < 0:
            raise ValueError(f"embargo must be >= 0, got {self.embargo}")
        if len(self.t1) < self.n_splits:
            raise ValueError(f"need at least {self.n_splits} rows for {self.n_splits} folds (got {len(self.t1)})")

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        n = len(self.t1)
        if X is not None and len(X) != n:
            raise ValueError(f"X has {len(X)} rows but t1 has {n}")
        idx = np.arange(n)
        for test in np.array_split(idx, self.n_splits):
            lo_t, hi_t = self.t0[test[0]], self.t1[test].max()
            overlap = (self.t0 <= hi_t) & (self.t1 >= lo_t)
            end = int(np.searchsorted(self.t0, hi_t, side="right")) - 1  # last row the test labels reach
            emb = (idx > end) & (idx <= end + self.embargo)
            train = idx[~overlap & ~emb]
            yield train, test

    def describe(self) -> list[dict]:
        """Per fold: test rows, training rows kept, purged and embargoed counts."""
        out, n = [], len(self.t1)
        for train, test in self.split():
            dropped = n - len(test) - len(train)
            out.append({"test_start": int(test[0]), "test_end": int(test[-1]), "n_test": len(test),
                        "n_train": len(train), "n_purged_or_embargoed": int(dropped)})
        return out


def label_span_rows(t0, t1) -> int:
    """Longest label in rows: how many rows after its own each label reaches."""
    t0, t1 = _times(t0), _times(t1)
    end = np.searchsorted(t0, t1, side="right") - 1
    return int(max(0, (end - np.arange(len(t0))).max()))


def cpcv(n_samples: int, n_folds: int, n_test_folds: int, purge_rows: int, embargo_rows: int):
    """skfolio's CombinatorialPurgedCV (Lopez de Prado 2018, ch. 12); returns the splitter."""
    try:
        from skfolio.model_selection import CombinatorialPurgedCV
    except ImportError:
        raise SystemExit("--cpcv needs skfolio: pip install skfolio") from None
    return CombinatorialPurgedCV(n_folds=n_folds, n_test_folds=n_test_folds,
                                 purged_size=purge_rows, embargo_size=embargo_rows)


def cpcv_path_scores(model, X, y, cv, scoring: str = "accuracy") -> list[float]:
    """Fit on each CPCV split, score each test fold, assemble the recombined paths, score each path."""
    from sklearn.base import clone
    from sklearn.metrics import get_scorer
    scorer = get_scorer(scoring)
    path_ids = cv.get_path_ids()
    folds: dict[int, list] = {}
    for i, (train, tests) in enumerate(cv.split(X)):
        m = clone(model).fit(X[train], y[train])
        for j, te in enumerate(tests):
            folds.setdefault(int(path_ids[i, j]), []).append(
                (te, m.predict(X[te]), float(scorer(m, X[te], y[te]))))
    scores = []
    for pid in sorted(folds):
        if scoring == "accuracy":  # score the whole path at once
            idx = np.concatenate([te for te, _, _ in folds[pid]])
            yp = np.concatenate([p for _, p, _ in folds[pid]])
            scores.append(float((yp == y[idx]).mean()))
        else:
            scores.append(float(np.mean([s for _, _, s in folds[pid]])))
    return scores


def make_model(name: str, seed: int = 0):
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if name == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=seed)
    raise SystemExit(f"unknown --model {name}; one of rf, logistic, gbm")


def demo_data(n: int = 6000, h: int = 20, seed: int = 0):
    """Pure random walk: label = sign of the next h-step change; features look only backwards.
    There is nothing to learn, so honest accuracy is 0.5 (domain check 1.15)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 1, n + h + 200)
    p = np.cumsum(r)
    idx = np.arange(200, 200 + n)
    y = ((p[idx + h] - p[idx]) > 0).astype(int)
    X = np.c_[p[idx] - p[idx - 100], p[idx] - p[idx - 50], [r[i - 100:i].std() for i in idx]]
    return X, y, np.arange(n), np.arange(n) + h


def score_splits(model, X, y, splits, scoring="accuracy") -> list[float]:
    from sklearn.model_selection import cross_val_score
    return [float(s) for s in cross_val_score(model, X, y, cv=list(splits), scoring=scoring)]


def compare(X, y, t0, t1, folds: int, embargo: int, model, scoring="accuracy", seed=0) -> dict:
    from sklearn.model_selection import KFold
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["shuffled_kfold"] = score_splits(model, X, y, KFold(folds, shuffle=True, random_state=seed).split(X), scoring)
        out["contiguous_kfold_unpurged"] = score_splits(model, X, y, KFold(folds).split(X), scoring)
        out["purged_embargoed_kfold"] = score_splits(model, X, y, PurgedKFold(folds, t1=t1, t0=t0, embargo=embargo).split(X), scoring)
    return {k: {"folds": v, "mean": float(np.mean(v))} for k, v in out.items()}


def markdown(res: dict, header: str, scoring: str) -> str:
    L = [f"## Cross-validation: {header}", "", f"| Scheme | mean {scoring} | per fold |", "|---|---|---|"]
    names = {"shuffled_kfold": "Shuffled K-fold (leaks)", "contiguous_kfold_unpurged": "Contiguous K-fold, no purge",
             "purged_embargoed_kfold": "Purged + embargoed K-fold"}
    for k, v in res["scores"].items():
        L.append(f"| {names.get(k, k)} | {v['mean']:.4f} | {', '.join(f'{x:.3f}' for x in v['folds'])} |")
    if "cpcv" in res:
        c = res["cpcv"]
        L.append(f"| CPCV, {c['n_paths']} paths | {np.mean(c['path_scores']):.4f} | paths: min {min(c['path_scores']):.3f}, "
                 f"max {max(c['path_scores']):.3f} |")
    L += ["", f"Label span: up to {res['label_span_rows']} rows; purge by label overlap; embargo {res['embargo']} rows."]
    s = res["scores"]
    if "shuffled_kfold" in s:
        gap = s["shuffled_kfold"]["mean"] - s["purged_embargoed_kfold"]["mean"]
        L.append(f"Shuffled minus purged: {gap:+.4f}. " + (
            "The shuffled score is inflated by overlapping labels: report the purged one." if gap > 0.01 else
            "No material leakage gap at this label length."))
    return "\n".join(L)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demo", action="store_true", help="random-walk leakage demo (seeded)")
    p.add_argument("--input", help="your samples (Parquet/CSV), one row per sample, in time order")
    p.add_argument("--time-col", default="time", help="time column = label start t0, if any [time]")
    p.add_argument("--features", help="comma-separated feature columns")
    p.add_argument("--label", default="y", help="label column [y]")
    p.add_argument("--t1-col", help="column with each label's end (same type as the time column, or a row number)")
    p.add_argument("--horizon", type=int, help="label length in rows when there is no --t1-col")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--embargo", type=int, help="rows embargoed after the test labels end [one label span]")
    p.add_argument("--model", default="rf", help="rf (default), logistic or gbm")
    p.add_argument("--scoring", default="accuracy", help="any scikit-learn scorer name [accuracy]")
    p.add_argument("--compare-shuffled", action="store_true", help="also run shuffled and unpurged K-fold")
    p.add_argument("--cpcv", action="store_true", help="combinatorial purged CV (skfolio)")
    p.add_argument("--test-folds", type=int, default=2, help="test folds per CPCV split [2]")
    p.add_argument("--splits-only", action="store_true", help="only build the folds (write them with --json)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", help="write the result as JSON here")
    args = p.parse_args(argv)

    if args.demo:
        X, y, t0, t1 = demo_data(seed=args.seed)
        header, args.compare_shuffled = "pure random walk, label = sign of the next 20-step change (n = 6000)", True
    else:
        if not args.input:
            raise SystemExit("pass --input samples.parquet (or --demo)")
        try:
            df = qsio.load_table(args.input, time_col=args.time_col)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(str(e)) from None
        n, has_time = len(df), args.time_col in df.columns
        need = [c for c in ([args.t1_col] if args.t1_col else [])
                + ([] if args.splits_only else (args.features or "").split(",") + [args.label]) if c]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise SystemExit(f"no column(s) {missing} in {args.input}; columns are {list(df.columns)}. "
                             "Pass --features, --label and --t1-col with names from the file")
        if args.t1_col:
            t1 = df[args.t1_col]
            if t1.isna().any():
                raise SystemExit(f"{int(t1.isna().sum())} rows have no '{args.t1_col}' (label end unknown): "
                                 "drop them; an unknown label end cannot be purged")
            is_int = t1.dtype.kind in "iu" or (t1.dtype.kind == "f" and bool((t1 == t1.round()).all()))
            if is_int and t1.max() >= 1e9:  # epoch seconds or ms, not row numbers
                if not has_time:
                    raise SystemExit(f"'{args.t1_col}' holds epoch times (up to {t1.max()}), not row numbers "
                                     f"(the file has {n} rows): add the label start as a '{args.time_col}' column")
                try:
                    t0, t1 = _times(df[args.time_col]), _times(qsio.to_utc(t1, args.t1_col))
                except ValueError as e:
                    raise SystemExit(str(e)) from None
            elif is_int:  # label end as a row number
                t0, t1 = np.arange(n), t1.to_numpy(dtype="int64")
            elif not has_time:
                raise SystemExit(f"'{args.t1_col}' is not a row number, so it needs the label start too: "
                                 f"add a '{args.time_col}' column (or name it with --time-col)")
            else:
                t0, t1 = _times(df[args.time_col]), _times(t1)
        elif args.horizon is not None:
            t0, t1 = np.arange(n), np.arange(n) + args.horizon
        else:
            raise SystemExit("say where each label ends: --t1-col or --horizon (rows). Without it no "
                             "splitter can purge, and overlapping labels leak.")
        header = f"your file {args.input}"
        if not args.splits_only:
            if not args.features:
                raise SystemExit("pass --features f1,f2,... (or --splits-only)")
            cols = args.features.split(",")
            X, y = df[cols].to_numpy(dtype=float), df[args.label].to_numpy()
    try:
        span = label_span_rows(t0, t1)
        emb = span if args.embargo is None else args.embargo
        PurgedKFold(args.folds, t1=t1, t0=t0, embargo=emb)
    except (ValueError, TypeError) as e:
        raise SystemExit(f"cannot build the folds: {e}") from None
    res: dict = {"label_span_rows": span, "embargo": emb, "folds": args.folds}
    if args.splits_only:
        if args.cpcv:
            raise SystemExit("--splits-only prints PurgedKFold indices only; omit --splits-only to run --cpcv")
        cv = PurgedKFold(args.folds, t1=t1, t0=t0, embargo=emb)
        res["fold_summary"] = cv.describe()
        res["splits"] = [{"train": tr.tolist(), "test": te.tolist()} for tr, te in cv.split()]
        for f in res["fold_summary"]:
            print(f"fold rows {f['test_start']}-{f['test_end']}: train {f['n_train']}, "
                  f"purged or embargoed {f['n_purged_or_embargoed']}")
    else:
        model = make_model(args.model, args.seed)
        if args.compare_shuffled:
            res["scores"] = compare(X, y, t0, t1, args.folds, emb, model, args.scoring, args.seed)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                v = score_splits(model, X, y, PurgedKFold(args.folds, t1=t1, t0=t0, embargo=emb).split(X), args.scoring)
            res["scores"] = {"purged_embargoed_kfold": {"folds": v, "mean": float(np.mean(v))}}
        if args.cpcv:
            cv = cpcv(len(X), args.folds, args.test_folds, span, emb)
            ps = cpcv_path_scores(model, X, y, cv, args.scoring)
            res["cpcv"] = {"n_splits": int(cv.n_splits), "n_paths": int(cv.n_test_paths), "path_scores": ps}
        print(markdown(res, header, args.scoring))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2, default=str)
    return res


if __name__ == "__main__":
    main()
