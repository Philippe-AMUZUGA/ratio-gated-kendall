"""Public results, curves, bootstrap intervals and reference implementation."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import numpy as np
import pandas as pd
from typing import Optional
from ._numpy_core import (_inputs, _gate, _profile, _levels, _at_levels,
                          _result, g_star, tau_g as _tau_dict,
                          _ratio_threshold, _pred_profile, _reliability_counts,
                          _rstar, _check_rstar_args)


@dataclass(frozen=True)
class RGKResult:
    tau: float
    concordance: float
    C: int
    D: int
    pred_ties: int
    n_comparable: int
    g: float


def tau_g(y_true, y_pred, g=0.0, scale="log10") -> RGKResult:
    """Compute agreement for measured gaps h > 0 and h >= c - min(1e-12, 1e-6 c), c = log10(1+g).

    Convert both inputs to log10 when scale='life'. C and D count matching
    and opposite nonzero ordering signs. Prediction ties count separately.
    tau=(C-D)/(C+D) and concordance=C/(C+D), both NaN if C+D=0.
    n_comparable includes prediction ties. tau is not monotone in g.
    """
    return RGKResult(**_tau_dict(y_true, y_pred, g, scale))


def tau_curve(y_true, y_pred, g_values=None, scale="log10") -> pd.DataFrame:
    """Evaluate supplied gates, or zero and every distinct observed gap threshold.

    Counts use the inclusive gate and its small log10 tolerance. tau is not
    monotone in g. Default thresholds include all observed gap levels;
    floating-point tolerance can make adjacent levels have identical counts.
    The default curve and inverse use O(n**2) memory and O(n**2 log n) sorting.
    """
    a, b = _inputs(y_true, y_pred, scale)
    if g_values is not None:
        records = [_tau_dict(a, b, g) for g in g_values]
    else:
        h, counts = _profile(a, b)
        levels = _levels(h)
        C, D, T = _at_levels(h, counts, levels)
        records = [_result(int(c), int(d), int(t), g)
                   for c, d, t, g in zip(C, D, T, levels)]
    return pd.DataFrame(records, columns=["g", "tau", "concordance", "C", "D",
                                         "pred_ties", "n_comparable"])


def bootstrap_ci(y_true, y_pred, g=0.0, groups=None, n_boot=2000,
                 level=0.95, seed=0, scale="log10"):
    """Percentile interval from row or whole-cluster resampling.

    Draw as many clusters as observed, with replacement, preserving every
    row and multiplicity within a drawn cluster. Undefined replicates are
    omitted; return (nan, nan) if all replicates are undefined. A sampled
    single-row cluster is undefined as well. No finite-sample correction.
    """
    a, b = _inputs(y_true, y_pred, scale)
    _gate(g)
    values = []
    for idx in _resamples(len(a), groups, n_boot, level, seed):
        if len(idx) >= 2:
            value = tau_g(a[idx], b[idx], g).tau
            if math.isfinite(value):
                values.append(value)
    if not values:
        return float("nan"), float("nan")
    return tuple(float(x) for x in np.quantile(values, [(1-level)/2, (1+level)/2]))


def _resamples(n, groups, n_boot, level, seed):
    """Yield bootstrap row indices: n rows, or as many whole clusters as observed."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, numbers.Integral) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    clusters = None
    if groups is not None:
        groups = np.asarray(groups, dtype=object)
        if groups.ndim != 1 or len(groups) != n or np.any(pd.isna(groups)):
            raise ValueError("groups must have one nonmissing label per row")
        codes, labels = pd.factorize(groups)
        clusters = [np.flatnonzero(codes == k) for k in range(len(labels))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        if clusters is None:
            yield rng.integers(n, size=n)
        else:
            yield np.concatenate([clusters[k] for k in
                                  rng.integers(len(clusters), size=len(clusters))])


def ordering_reliability(y_true, y_pred, ratios, scale="log10", groups=None,
                         n_boot=None, level=0.95, seed=0) -> pd.DataFrame:
    """Ordering reliability R(r): share of pairs in the right order beyond a predicted ratio.

    For each predicted life ratio r >= 1, a pair of tests enters when its
    measured lives differ, its predictions differ, and its predictions
    differ by a factor of at least r (predicted log10 gap
    >= c - min(1e-12, 1e-6 c), c = log10(r)). R(r) = C/(C+D), with C and D
    the pairs whose measured order agrees or disagrees with the predicted
    order. R(r) is an estimate from the tests supplied; it describes the
    order of two predictions, not the accuracy of the predicted ratio.

    Returns a DataFrame with columns ratio, pairs (C+D), concordant,
    discordant and reliability, one row per supplied ratio. With an integer
    n_boot, columns low and high hold percentile intervals at the central
    probability level, from resampling n rows or, with groups, as many whole
    clusters as observed (for example whole sources), the same draws serving
    every ratio. Replicates with no entering pair at a ratio are omitted for
    that ratio; NaN when all are omitted.
    """
    a, b = _inputs(y_true, y_pred, scale)
    ratios = np.atleast_1d(np.asarray(ratios, dtype=float))
    if ratios.ndim != 1:
        raise ValueError("ratios must be a scalar or a one-dimensional sequence")
    checked = [_ratio_threshold(r) for r in ratios]
    thresholds = np.array([t for _, t in checked], dtype=float)
    h, counts = _pred_profile(a, b)
    C, D = _reliability_counts(h, counts, thresholds)
    n = C + D
    frame = pd.DataFrame({
        "ratio": [r for r, _ in checked],
        "pairs": n.astype(int),
        "concordant": C.astype(int),
        "discordant": D.astype(int),
        "reliability": np.divide(C, n, out=np.full(len(n), np.nan), where=n > 0),
    })
    if n_boot is not None:
        draws = [[] for _ in checked]
        for idx in _resamples(len(a), groups, n_boot, level, seed):
            hb, cb = _pred_profile(a[idx], b[idx])
            Cb, Db = _reliability_counts(hb, cb, thresholds)
            for k, (c, d) in enumerate(zip(Cb, Db)):
                if c + d:
                    draws[k].append(c / (c + d))
        q = [(1 - level) / 2, (1 + level) / 2]
        bounds = [np.quantile(v, q) if v else (np.nan, np.nan) for v in draws]
        frame["low"] = [float(x[0]) for x in bounds]
        frame["high"] = [float(x[1]) for x in bounds]
    return frame


@dataclass(frozen=True)
class RStarResult:
    """Inverse reading r*(P); bootstrap fields are None without n_boot."""
    ratio: Optional[float]
    pairs: Optional[int]
    reliability: Optional[float]
    low: Optional[float] = None
    high: Optional[float] = None
    median: Optional[float] = None
    n_undefined: Optional[int] = None


def ratio_for_reliability(y_true, y_pred, reliability, min_pairs=50,
                          scale="log10", groups=None, n_boot=None,
                          level=0.95, seed=0) -> RStarResult:
    """Inverse reading r*(P): predicted ratio beyond which the order holds with share >= P.

    The candidates are the ratio 1 and the distinct observed predicted
    ratios of the pairs entering R(r) (same pair rule as
    ordering_reliability); a candidate counts every pair at or above it,
    tied predicted ratios included. r* is the smallest candidate r such
    that every candidate r' >= r with at least min_pairs entering pairs has
    R(r') >= reliability, r itself being such a candidate, so R(r*) >= P
    always holds. The same rule serves the bootstrap replicates. ratio is None when no candidate qualifies, for example
    P = 1 with a discordant pair at the largest eligible ratio. This is the
    observed-ratio convention, as for g_star. pairs and reliability are
    the count and share at r*. r* is an estimate from the tests supplied:
    the order beyond r* is estimated with this reliability, the ratio of
    the lives is not predicted.

    With an integer n_boot, low and high are percentile bounds and median
    the median of r* over the replicates where it is defined (row or whole
    cluster resampling as in ordering_reliability); n_undefined counts
    replicates without a qualifying candidate.
    """
    a, b = _inputs(y_true, y_pred, scale)
    target, min_pairs = _check_rstar_args(reliability, min_pairs)
    found = _rstar(*_pred_profile(a, b), target, min_pairs)
    ratio, pairs, share = found if found is not None else (None, None, None)
    if n_boot is None:
        return RStarResult(ratio, pairs, share)
    values, undefined = [], 0
    for idx in _resamples(len(a), groups, n_boot, level, seed):
        q = _rstar(*_pred_profile(a[idx], b[idx]), target, min_pairs)
        if q is None:
            undefined += 1
        else:
            values.append(q[0])
    if not values:
        return RStarResult(ratio, pairs, share, None, None, None, undefined)
    low, median, high = np.quantile(values, [(1 - level) / 2, 0.5, (1 + level) / 2])
    return RStarResult(ratio, pairs, share, float(low), float(high),
                       float(median), undefined)


def _brute_force(y_true, y_pred, g=0.0, scale="log10"):
    """Independent scalar pair loop for testing, never used by the public API."""
    try:
        a = [float(x) for x in y_true]
        b = [float(x) for x in y_pred]
    except (TypeError, ValueError) as exc:
        raise ValueError("Inputs must be one-dimensional numeric sequences") from exc
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Inputs must have equal lengths n >= 2")
    if not all(math.isfinite(x) for x in a + b):
        raise ValueError("Inputs must contain only finite values")
    if scale not in ("life", "log10"):
        raise ValueError("scale must be 'life' or 'log10'")
    if scale == "life":
        if any(x <= 0 for x in a + b):
            raise ValueError("Lives must be strictly positive")
        a = [math.log10(x) for x in a]
        b = [math.log10(x) for x in b]
    g, threshold = _gate(g)
    C = D = ties = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            delta = a[i] - a[j]
            if delta == 0 or abs(delta) < threshold:
                continue
            pred = b[i] - b[j]
            if pred == 0:
                ties += 1
            elif (delta > 0) == (pred > 0):
                C += 1
            else:
                D += 1
    return RGKResult(**_result(C, D, ties, g))
