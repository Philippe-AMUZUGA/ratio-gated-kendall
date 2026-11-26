# ratio-gated-kendall

Engineers comparing design alternatives often care most about getting the order
right when measured lives differ substantially. This metric reports rank
agreement after a ratio gate excludes measured pairs that are too close.
It measures ordering, not prediction accuracy or calibration.

## Installation

Python 3.10 or later, NumPy and pandas (1.5 or later) are required:

```sh
pip install git+https://github.com/Philippe-AMUZUGA/ratio-gated-kendall.git
```

From a local checkout:

```sh
pip install .
```

The sibling `simple/ratio_gated_kendall.py` is a standalone NumPy-only version.
Copy that file, together with the `LICENSE` file, into your project and import `tau_g`, `g_star`,
`ordering_reliability` and `ratio_for_reliability` from it. Its `tau_g` returns a dictionary
instead of a dataclass, `ordering_reliability` a list of dictionaries and `ratio_for_reliability`
the ratio alone (or None); bootstrap intervals are only in the package.

## Definition and interpretation

Supply measured and predicted log10 lives, or positive lives with `scale="life"`.
Both inputs must be finite one-dimensional arrays of equal length, with n >= 2.
Every unordered pair has measured log10 gap h. It is comparable when
`h > 0` and `h >= c - min(1e-12, 1e-6 c)` with `c = log10(1 + g)`, with finite g >= 0.
Among comparable pairs:

* C counts matching nonzero ordering signs.
* D counts opposite ordering signs.
* `pred_ties` counts equal predictions, contributing to neither C nor D.
* `n_comparable = C + D + pred_ties` includes these prediction ties.

`tau_g = (C - D) / (C + D)` and `concordance = C / (C + D) = (1 + tau_g)/2`.
Both are NaN when C + D = 0. Measured ties are always excluded.
At g = 0 without ties this equals Kendall's tau-a and tau-b. With prediction
ties it is Goodman-Kruskal gamma restricted to distinct measured values.

The intended interpretation is: "tau_g = 1 means every observed pair whose
measured lives differ by at least a factor (1+g) is ranked in the right order
by the model". Precisely, this statement applies to pairs with non-tied
predictions: prediction ties are excluded from the denominator. Always inspect
`pred_ties` before making the unrestricted statement. The log10 tolerance can
also admit pairs infinitesimally below the stated factor.

tau_g is not monotone in general: increasing g can remove either concordant
or discordant pairs. The counts and minimum support matter as much as tau.

## Inverse and threshold convention

The continuous inverse is conceptually

```text
inf {g >= 0: tau(g') >= target for every g' >= g with C(g')+D(g') >= min_pairs}.
```

There are two mathematical boundary issues in this expression. An empty tail
satisfies a universal condition vacuously, whereas an unreachable target must
return None. Also, an inclusive gate keeps pairs at the boundary; an infimum
need not itself satisfy the target. The log10 tolerance (at most 1e-12) shifts the removal
boundary from h to a value slightly above h. Thus an exact continuous infimum and an inverse
that always passes a round trip cannot both be guaranteed.

This implementation uses the **observed-threshold convention** (a target that is reached only through a finite gate
beyond the largest observed gap returns None, which here means that no qualifying suffix exists on the observed grid):
evaluate zero and every distinct `g = 10**h - 1` for positive measured gaps h,
then scan these levels in reverse. Return the earliest eligible level for
which every later eligible level meets the target. Eligibility means
`C + D >= min_pairs`, excluding prediction ties. Return None if there is no
qualifying eligible suffix. `min_pairs` is a positive integer, target is in
[-1, 1]. This is exact on the observed threshold grid and gives the
round trip on that grid; it is not the continuous infimum in general.

For example, measured `[0, 1, 3]` and predicted `[1, 0, 2]` have one discordant
pair with gap 1. For target 1, the observed-grid inverse is 99 (gap 2).
The continuous infimum is approximately 9, where that
discordant pair is still included at exact equality. These differ materially.

## Comparative use

tau_g gates pairs by their *measured* lives, which is how a validation is
reported. When the model is used to choose between two designs, only the
*predictions* are known. Two readings of the same pairs answer that question.

**Direct reading, ordering reliability R(r).** For a predicted life ratio
r >= 1, take every pair of tests whose predictions differ by a factor of at
least r (predicted log10 gap >= log10 r, with the same small tolerance as
above). Pairs with equal measured lives and pairs with equal predictions are
excluded. R(r) is the share of the remaining pairs in which the measured
order matches the predicted order, C/(C+D). For example, R(2) = 0.94 reads:
among the tests supplied, when the model predicted one life at least twice
the other, the measured order agreed in 94 % of the pairs.

**Inverse reading, r\*(P).** The candidate ratios are 1 and every distinct
observed predicted ratio; a ratio gate admits every pair at or above the
ratio, so pairs with tied predicted ratios always enter together. For a
target reliability P, r\* is the smallest candidate r such that every
candidate r' >= r whose R(r') rests on at least `min_pairs` pairs (50 by
default) has R(r') >= P; r itself is one of these candidates, so
R(r\*) >= P. Bootstrap replicates use the same rule. This is the observed-ratio convention, as for g_star. None means
that no observed ratio qualifies, for instance P = 1 when a discordant pair
remains near the largest predicted ratios.

Both readings concern the order of two predictions. The order is estimated
with a reliability; the ratio is not predicted: R(r) says nothing about how
close the predicted ratio is to the measured one. R(r) and r\*(P) are
estimates from a given set of tests, with their sampling uncertainty, and
are not assured properties of the model outside that set. Report the pair
counts, and prefer a bootstrap over whole groups (for example whole sources
or laboratories) when tests within a group are related.

```python
from rgkendall import ordering_reliability, ratio_for_reliability

table = ordering_reliability(measured, predicted, ratios=[1, 1.5, 2, 3])
print(table)   # ratio, pairs, concordant, discordant, reliability
rstar = ratio_for_reliability(measured, predicted, reliability=0.95, min_pairs=50)
print(rstar.ratio, rstar.pairs, rstar.reliability)   # ratio is None if not reached
# percentile intervals from resampling whole sources
table = ordering_reliability(measured, predicted, [2], groups=sources, n_boot=2000, seed=1)
rstar = ratio_for_reliability(measured, predicted, 0.95, groups=sources, n_boot=2000, seed=1)
print(rstar.low, rstar.median, rstar.high, rstar.n_undefined)
```

With `n_boot`, `ordering_reliability` adds the columns `low` and `high`, using
the same draws for every ratio and omitting replicates with no entering pair.
`ratio_for_reliability` returns an `RStarResult` whose `low`, `median` and
`high` are taken over the replicates where r\* exists; `n_undefined` counts
the others. A large `n_undefined` means the target is not reached reliably.

## Python examples

```python
from rgkendall import tau_g, tau_curve, g_star, bootstrap_ci

measured = [5.0, 5.3, 6.0, 6.4]
predicted = [5.1, 5.0, 6.2, 6.3]
result = tau_g(measured, predicted, g=0.1)
print(result.tau, result.concordance, result.C, result.D, result.pred_ties)
curve = tau_curve(measured, predicted)
print(g_star(measured, predicted, tau_target=0.9, min_pairs=2))
print(bootstrap_ci(measured, predicted, g=0.1, n_boot=2000, seed=0))
```

`tau_curve` columns are g, tau, concordance, C, D, pred_ties, n_comparable.
The default contains zero and all distinct representable observed gap
thresholds, sorted increasingly. Explicit `g_values` preserve input order
and duplicates. Float overflow thresholds cannot be represented and are omitted.

`bootstrap_ci` returns a percentile (low, high) tuple. With `groups`, draw as
many clusters as originally present, with replacement, including every row of
each drawn cluster and all repeated copies. Otherwise resample n rows.
Undefined replicates are omitted; all undefined replicates yield (NaN, NaN).
Missing cluster labels are rejected. `level` is the central interval probability.

Run the supplied example after installation. `examples/example_welded_joints.csv` is a synthetic table of 113 pairs
in 11 series, generated by `examples/make_synthetic_example.py` (fixed seed); it only illustrates the file format and
the calls, and carries no published measurement:

```sh
python examples/example.py
```

## Command line

```sh
rgkendall tau examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --g 0.1
rgkendall gstar examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --tau 1.0 --min-pairs 50
rgkendall curve examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --out curve.csv
rgkendall reliability examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --ratios 1 1.5 2 3
rgkendall rstar examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --reliability 0.95 --min-pairs 50 --groups source --n-boot 2000 --seed 1
```

All commands accept `--scale life`. tau, gstar and rstar print JSON; undefined
statistics and absent inverse values are JSON null. curve writes a CSV;
reliability prints a CSV, or writes it with `--out`. reliability and rstar
accept `--groups COLUMN --n-boot B --seed S --level L` for bootstrap intervals.
`python -m rgkendall.cli` also works.

## Computation and tests

The single-gate calculation uses vectorized NumPy blocks, visits each unordered
pair once, and uses O(n**2) time and O(n) working memory with a fixed block size.
The default full curve, the inverse g*, R(r) and r*(P) retain pair gaps and sort them, using
O(n**2) memory and O(n**2 log n) time. They are intended for smaller datasets;
at n = 20,000 a full curve can contain nearly 200 million rows. Bootstrap
cost scales with the replicate count. No performance claim is made without
a measured run on the target hardware.

```sh
pip install -e ".[test]"
python -m pytest --cov=rgkendall --cov-report=term-missing
```

The tests include 1000 tied random comparisons with a scalar reference,
SciPy agreement, inverse suffix checks, scale conversion, boundary cases,
row and cluster bootstrap, standalone parity and the CSV command line.
R(r) and r*(P) are checked against an independent scalar pair loop on 400
random tied cases, on boundary cases (tied lives or predictions, empty grid,
P = 1 not reached) and against a manual cluster bootstrap.
One further test reproduces the published values of the accompanying article when its
supplementary table is available (path in the environment variable `RGK_SUPPLEMENT`,
relative paths read from the repository root); it is skipped otherwise.
SciPy is only a test dependency. See CITATION.cff for citation metadata.

MIT license. Copyright (c) 2026 Philippe Amuzuga.
