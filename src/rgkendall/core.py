"""Public results, curves, bootstrap intervals and reference implementation."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import numpy as np
import pandas as pd
from ._numpy_core import (_inputs, _gate, _profile, _levels, _at_levels,
                          _result, g_star, tau_g as _tau_dict)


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
    if isinstance(n_boot, bool) or not isinstance(n_boot, numbers.Integral) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    clusters = None
    if groups is not None:
        groups = np.asarray(groups, dtype=object)
        if groups.ndim != 1 or len(groups) != len(a) or np.any(pd.isna(groups)):
            raise ValueError("groups must have one nonmissing label per row")
        codes, labels = pd.factorize(groups)
        clusters = [np.flatnonzero(codes == k) for k in range(len(labels))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        if clusters is None:
            idx = rng.integers(len(a), size=len(a))
        else:
            idx = np.concatenate([clusters[k] for k in
                                  rng.integers(len(clusters), size=len(clusters))])
        if len(idx) >= 2:
            value = tau_g(a[idx], b[idx], g).tau
            if math.isfinite(value):
                values.append(value)
    if not values:
        return float("nan"), float("nan")
    return tuple(float(x) for x in np.quantile(values, [(1-level)/2, (1+level)/2]))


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
