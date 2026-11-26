"""NumPy implementation shared with the standalone distribution."""
from __future__ import annotations

import math
import numbers
from typing import Optional
import numpy as np

_TOL = 1e-12
_LN10 = math.log(10.0)


def _inputs(y_true, y_pred, scale):
    a, b = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size < 2:
        raise ValueError("Inputs must be one-dimensional, equally sized, with n >= 2")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Inputs must contain only finite values")
    if scale not in ("life", "log10"):
        raise ValueError("scale must be 'life' or 'log10'")
    if scale == "life":
        if np.any(a <= 0) or np.any(b <= 0):
            raise ValueError("Lives must be strictly positive")
        a, b = np.log10(a), np.log10(b)
    return a, b


def _gate(g):
    g = float(g)
    if not math.isfinite(g) or g < 0:
        raise ValueError("g must be finite and nonnegative")
    cutoff = math.log1p(g) / _LN10
    return g, cutoff - min(_TOL, 1e-6 * cutoff)


def _blocks(a, b):
    # Sort measured values once. Each block contains only unordered pairs.
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    n = len(a)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        h = a[None, start:] - a[start:stop, None]
        valid = np.arange(start, n)[None, :] > np.arange(start, stop)[:, None]
        valid &= h > 0
        sign = np.sign(b[None, start:] - b[start:stop, None]).astype(np.int8)
        yield h, sign, valid


def _result(C, D, ties, g):
    n = C + D
    return dict(tau=(C - D) / n if n else float("nan"),
                concordance=C / n if n else float("nan"),
                C=int(C), D=int(D), pred_ties=int(ties),
                n_comparable=int(n + ties), g=float(g))


def tau_g(y_true, y_pred, g=0.0, scale="log10"):
    """Return ratio-gated agreement as a dictionary.

    Work in log10 lives (convert both inputs when scale='life'). A pair is
    comparable exactly when its measured gap h > 0 and
    h >= c - min(1e-12, 1e-6 c), with c = log10(1 + g). Concordant and discordant pairs have equal
    and opposite nonzero ordering signs, respectively. Prediction ties are
    counted separately. tau=(C-D)/(C+D), concordance=C/(C+D); both are NaN
    if C+D=0. n_comparable includes prediction ties. tau is not monotone
    in g. Inputs must be finite one-dimensional arrays of length n >= 2.
    """
    a, b = _inputs(y_true, y_pred, scale)
    g, threshold = _gate(g)
    C = D = ties = 0
    for h, sign, valid in _blocks(a, b):
        valid &= h >= threshold
        C += int(np.count_nonzero(valid & (sign > 0)))
        D += int(np.count_nonzero(valid & (sign < 0)))
        ties += int(np.count_nonzero(valid & (sign == 0)))
    return _result(C, D, ties, g)


def _profile(a, b):
    gaps, signs = [], []
    for h, sign, valid in _blocks(a, b):
        gaps.append(h[valid])
        signs.append(sign[valid])
    h, s = np.concatenate(gaps), np.concatenate(signs)
    order = np.argsort(h)
    h, s = h[order], s[order]
    # One suffix count per pair, plus an empty suffix.
    counts = []
    for value in (1, -1, 0):
        count = np.empty(len(s) + 1, dtype=np.int64)
        count[-1] = 0
        count[:-1] = np.cumsum((s == value)[::-1], dtype=np.int64)[::-1]
        counts.append(count)
    return h, counts


def _levels(h):
    with np.errstate(over="ignore"):
        levels = np.expm1(np.unique(h) * math.log(10.0))
    return np.unique(np.r_[0.0, levels[np.isfinite(levels)]])


def _at_levels(h, counts, levels):
    cutoff = np.log1p(levels) / _LN10
    threshold = cutoff - np.minimum(_TOL, 1e-6 * cutoff)
    indices = np.searchsorted(h, threshold, side="left")
    return [count[indices] for count in counts]


def g_star(y_true, y_pred, tau_target, min_pairs=1, scale="log10") -> Optional[float]:
    """Return the earliest observed threshold with a qualifying suffix.

    On levels {0} union {10**h-1 for distinct positive measured gaps h},
    return the smallest g such that every later level with C+D >= min_pairs
    has tau >= tau_target. Return None if no eligible level reaches the
    target. Ineligible levels do not satisfy the target vacuously. The
    curve is not monotone. The conceptual continuous definition is
    inf{g >= 0: tau(g') >= target for every g' >= g with C(g')+D(g')
    >= min_pairs}, excluding vacuous empty tails. This implementation
    uses the observed-threshold convention;
    an inclusive continuous gate can have an unattained infimum between
    these sampled levels. See the package README for the distinction.
    """
    a, b = _inputs(y_true, y_pred, scale)
    target = float(tau_target)
    if not math.isfinite(target) or not -1 <= target <= 1:
        raise ValueError("tau_target must be finite and in [-1, 1]")
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, numbers.Integral) or min_pairs < 1:
        raise ValueError("min_pairs must be a positive integer")
    h, counts = _profile(a, b)
    levels = _levels(h)
    C, D, _ = _at_levels(h, counts, levels)
    n = C + D
    eligible = n >= min_pairs
    tau = np.divide(C - D, n, out=np.full(len(n), np.nan), where=n > 0)
    suffix_ok = True
    answer = None
    for i in range(len(levels) - 1, -1, -1):
        if eligible[i]:
            suffix_ok = suffix_ok and tau[i] >= target
            if suffix_ok:
                answer = float(levels[i])
    return answer
