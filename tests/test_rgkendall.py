import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from rgkendall import (tau_g, tau_curve, g_star, bootstrap_ci,
                       ordering_reliability, ratio_for_reliability)
from rgkendall.core import _brute_force

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "example_welded_joints.csv"


def same(a, b):
    for field in ("C", "D", "pred_ties", "n_comparable", "g"):
        assert getattr(a, field) == getattr(b, field)
    for field in ("tau", "concordance"):
        x, y = getattr(a, field), getattr(b, field)
        assert (math.isnan(x) and math.isnan(y)) or abs(x-y) <= 1e-12


def test_scipy():
    scipy = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(210)
    for n in (2, 7, 101, 500):
        a, b = rng.normal(size=(2, n))
        reference_tau, _ = scipy.kendalltau(a, b)
        assert abs(tau_g(a, b).tau - reference_tau) <= 1e-12


@pytest.mark.parametrize("case", range(1000))
def test_random_reference(case):
    rng = np.random.default_rng(case)
    n = int(rng.integers(2, 41))
    a, b = rng.normal(size=(2, n))
    a = np.round(a, int(rng.integers(0, 3)))
    b = np.round(b, int(rng.integers(0, 3)))
    g = float(rng.uniform(0, 3))
    same(tau_g(a, b, g), _brute_force(a, b, g))


@pytest.mark.parametrize("case", range(80))
def test_inverse(case):
    rng = np.random.default_rng(2000 + case)
    n = int(rng.integers(2, 35))
    a, b = np.round(rng.normal(size=(2, n)), 1)
    target = float(rng.choice([-1, -0.5, 0, 0.5, 0.9, 1]))
    minimum = int(rng.integers(1, n*(n-1)//2+2))
    curve = tau_curve(a, b)
    eligible = curve.C + curve.D >= minimum
    expected = None
    for i in range(len(curve)):
        later = eligible & (curve.g >= curve.g.iloc[i])
        if eligible.iloc[i] and (curve.loc[later, "tau"] >= target).all():
            expected = float(curve.g.iloc[i])
            break
    actual = g_star(a, b, target, minimum)
    assert actual == expected
    if actual is not None:
        later = eligible & (curve.g >= actual)
        assert (curve.loc[later, "tau"] >= target).all()
        index = int(np.flatnonzero(curve.g.to_numpy() == actual)[0])
        if index:
            previous = curve.g.iloc[index-1]
            suffix = eligible & (curve.g >= previous)
            assert (curve.loc[suffix, "tau"] < target).any()
        for g in curve.loc[later, "g"]:
            assert tau_g(a, b, g).tau >= target


def test_scale():
    rng = np.random.default_rng(17)
    a, b = rng.uniform(1, 9, size=(2, 60))
    for g in (0, 0.1, 1, 3):
        same(tau_g(10**a, 10**b, g, "life"), tau_g(a, b, g))
    expected = g_star(a, b, 0.1)
    actual = g_star(10**a, 10**b, 0.1, scale="life")
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


@pytest.mark.parametrize("a,b", [([], []), ([1], [2]), ([1, 2], [1]),
                                ([[1, 2]], [[2, 1]]), ([1, np.nan], [1, 2]),
                                ([1, 2], [1, np.inf])])
def test_bad_inputs(a, b):
    with pytest.raises(ValueError):
        tau_g(a, b)


@pytest.mark.parametrize("a,b", [([0, 1], [1, 2]), ([-1, 1], [1, 2]),
                                ([1, 2], [0, 1])])
def test_bad_lives(a, b):
    with pytest.raises(ValueError):
        tau_g(a, b, scale="life")


def test_empty_and_ties():
    assert math.isnan(tau_g([1, 1], [2, 3]).tau)
    assert math.isnan(tau_g([1, 2], [2, 3], g=100).tau)
    result = tau_g([1, 2, 3], [0, 0, 1])
    assert (result.C, result.D, result.pred_ties, result.n_comparable) == (2, 0, 1, 3)
    assert result.tau == 1 and result.concordance == 1
    assert g_star([1, 1], [1, 2], 0) is None
    assert g_star([1, 2, 3], [3, 2, 1], 0) is None
    assert g_star([1, 2], [1, 2], 1, min_pairs=2) is None


def test_nonmonotone_and_tolerance():
    a, b = [0, 1, 3, 7], [0, 2, 1, 3]
    values = tau_curve(a, b).tau.to_numpy()
    assert np.any(np.diff(values) < 0) and np.any(np.diff(values) > 0)
    g = 10**0.3 - 1
    assert tau_g([0, 0.3-0.5e-12], [0, 1], g).C == 1
    assert tau_g([0, 0.3-2e-12], [0, 1], g).n_comparable == 0


def test_tiny_gate_is_strict():
    # gap 1e-14 is far below log10(1 + 1e-13) = 4.3e-14: the pair must not be counted
    assert tau_g([0, 1e-14], [0, 1], 1e-13).n_comparable == 0
    assert tau_g([0, 1e-13], [0, 1], 1e-13).C == 1


def test_mixed_type_cluster_labels():
    a, b, groups = [0, 1, 2, 4, 5], [0, 2, 1, 4, 3], [1, "1", 2, 3, 3]
    clusters = [np.array([0]), np.array([1]), np.array([2]), np.array([3, 4])]
    rng, values = np.random.default_rng(7), []
    for _ in range(100):
        idx = np.concatenate([clusters[k] for k in rng.integers(4, size=4)])
        if len(idx) >= 2:
            value = _brute_force(np.array(a)[idx], np.array(b)[idx]).tau
            if math.isfinite(value):
                values.append(value)
    expected = np.quantile(values, [0.025, 0.975])
    assert bootstrap_ci(a, b, groups=groups, n_boot=100, seed=7) == pytest.approx(expected)


def test_inverse_observed_threshold_convention():
    a, b = [0, 1, 3], [1, 0, 2]
    assert tau_g(a, b, 9).tau == pytest.approx(1/3)
    assert tau_g(a, b, 10).tau == 1
    assert g_star(a, b, 1) == pytest.approx(99)


@pytest.mark.parametrize("g", [-1, np.nan, np.inf])
def test_invalid_g(g):
    with pytest.raises(ValueError):
        tau_g([1, 2], [1, 2], g)


def test_validation():
    for kwargs in ({"tau_target": 2}, {"tau_target": np.nan},
                   {"tau_target": 0, "min_pairs": 0},
                   {"tau_target": 0, "min_pairs": 1.5}):
        with pytest.raises(ValueError):
            g_star([1, 2], [1, 2], **kwargs)
    with pytest.raises(ValueError):
        tau_g([1, 2], [1, 2], scale="invalid")
    for kwargs in ({"n_boot": 0}, {"level": 1}, {"groups": [1]},
                   {"groups": [1, None]}):
        with pytest.raises(ValueError):
            bootstrap_ci([1, 2], [1, 2], **kwargs)


def test_curve_supplied():
    a, b, levels = [0, 0, 1, 3], [1, 2, 2, 0], [1, 0, 0.1, 1]
    curve = tau_curve(a, b, levels)
    assert list(curve.columns) == ["g", "tau", "concordance", "C", "D", "pred_ties", "n_comparable"]
    assert curve.g.tolist() == levels
    for record, g in zip(curve.to_dict("records"), levels):
        expected = tau_g(a, b, g)
        for name in ("tau", "concordance", "C", "D", "pred_ties", "n_comparable"):
            assert record[name] == getattr(expected, name)
    assert tau_curve(a, b, []).empty
    assert len(tau_curve([0, 0], [0, 1])) == 1


def test_bootstrap():
    a, b = np.arange(10), np.arange(10)
    assert bootstrap_ci(a, b, n_boot=50) == (1, 1)
    assert bootstrap_ci(a, b, groups=np.repeat(["a", "b"], 5), n_boot=50) == (1, 1)
    assert all(math.isnan(x) for x in bootstrap_ci([1, 1], [0, 1], n_boot=10))
    pred = [3, 1, 7, 0, 2, 5, 4, 9, 8, 6]
    assert bootstrap_ci(a, pred, n_boot=40, seed=42) == bootstrap_ci(a, pred, n_boot=40, seed=42)


def test_cluster_bootstrap_matches_manual():
    a, b, groups = [0, 1, 2, 4, 5], [0, 2, 1, 4, 3], ["a", "a", "b", "c", "c"]
    clusters = [np.array([0, 1]), np.array([2]), np.array([3, 4])]
    rng, values = np.random.default_rng(99), []
    for _ in range(100):
        idx = np.concatenate([clusters[k] for k in rng.integers(3, size=3)])
        if len(idx) >= 2:
            value = _brute_force(np.array(a)[idx], np.array(b)[idx]).tau
            if math.isfinite(value):
                values.append(value)
    expected = np.quantile(values, [0.025, 0.975])
    assert bootstrap_ci(a, b, groups=groups, n_boot=100, seed=99) == pytest.approx(expected)


def test_cli(tmp_path):
    base = [sys.executable, "-m", "rgkendall.cli"]
    columns = [str(EXAMPLE), "--true", "log10N_measured", "--pred", "log10N_predicted"]
    result = subprocess.run(base + ["tau"] + columns + ["--g", "0.1"], capture_output=True, text=True, check=True)
    frame = pd.read_csv(EXAMPLE)
    assert json.loads(result.stdout)["tau"] == tau_g(frame.log10N_measured, frame.log10N_predicted, 0.1).tau
    result = subprocess.run(base + ["gstar"] + columns + ["--tau", "1", "--min-pairs", "50"], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == g_star(frame.log10N_measured, frame.log10N_predicted, 1, 50)
    out = tmp_path / "curve.csv"
    subprocess.run(base + ["curve"] + columns + ["--out", str(out)], check=True)
    assert len(pd.read_csv(out)) == len(tau_curve(frame.log10N_measured, frame.log10N_predicted))
    error = subprocess.run(base + ["tau"] + columns + ["--g", "-1"], capture_output=True)
    assert error.returncode == 2


def test_standalone():
    path = ROOT / "simple" / "ratio_gated_kendall.py"
    assert path.is_file(), path
    spec = importlib.util.spec_from_file_location("standalone", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    a, b = [0, 1, 3, 7], [0, 2, 1, 3]
    assert module.tau_g(a, b) == vars(tau_g(a, b))
    assert module.g_star(a, b, 0.9) == g_star(a, b, 0.9)


def test_cli_in_process(tmp_path, capsys):
    from rgkendall import cli
    columns = [str(EXAMPLE), "--true", "log10N_measured", "--pred", "log10N_predicted"]
    frame = pd.read_csv(EXAMPLE)
    cli.main(["tau"] + columns + ["--g", "0.1"])
    assert json.loads(capsys.readouterr().out)["tau"] == tau_g(frame.log10N_measured, frame.log10N_predicted, 0.1).tau
    cli.main(["gstar"] + columns + ["--tau", "0.9", "--min-pairs", "50"])
    assert json.loads(capsys.readouterr().out) == g_star(frame.log10N_measured, frame.log10N_predicted, 0.9, 50)
    out = tmp_path / "curve.csv"
    cli.main(["curve"] + columns + ["--out", str(out)])
    assert out.exists()
    with pytest.raises(SystemExit):
        cli.main(["tau"] + columns + ["--g", "-1"])


@pytest.mark.parametrize("args", [(["a"], [1.0]), ([1.0], [1.0]), ([1.0, float("nan")], [1.0, 2.0])])
def test_brute_force_validation(args):
    from rgkendall.core import _brute_force
    with pytest.raises(ValueError):
        _brute_force(*args)


# Ordering reliability R(r) and inverse r*(P)

def _scalar_reliability(a, b, ratio):
    """Independent pair loop: pairs with untied lives and predictions, predicted gap >= log10(ratio)."""
    c = math.log10(ratio)
    threshold = c - min(1e-12, 1e-6 * c)
    C = D = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            dy, dp = a[i] - a[j], b[i] - b[j]
            if dy == 0 or dp == 0 or abs(dp) < threshold:
                continue
            if (dy > 0) == (dp > 0):
                C += 1
            else:
                D += 1
    return C, D


def _scalar_rstar(a, b, target, min_pairs):
    n = len(a)
    gaps = sorted({abs(b[i] - b[j]) for i in range(n) for j in range(i + 1, n)
                   if a[i] != a[j] and b[i] != b[j]})
    rows = [(10 ** h,) + _scalar_reliability(a, b, 10 ** h) for h in [0.0] + gaps]
    eligible = [(r, C / (C + D)) for r, C, D in rows if C + D >= min_pairs]
    for k, (r, share) in enumerate(eligible):
        if all(s >= target for _, s in eligible[k:]):
            return r
    return None


@pytest.mark.parametrize("case", range(300))
def test_reliability_reference(case):
    rng = np.random.default_rng(5000 + case)
    n = int(rng.integers(2, 40))
    a, b = rng.normal(size=(2, n))
    a = np.round(a, int(rng.integers(0, 3)))
    b = np.round(b, int(rng.integers(0, 3)))
    ratios = [1.0] + list(10 ** rng.uniform(0, 2, size=3))
    table = ordering_reliability(a, b, ratios)
    assert table.ratio.tolist() == ratios
    for row, ratio in zip(table.itertuples(), ratios):
        C, D = _scalar_reliability(list(a), list(b), ratio)
        assert (row.concordant, row.discordant, row.pairs) == (C, D, C + D)
        if C + D:
            assert row.reliability == pytest.approx(C / (C + D), abs=1e-15)
        else:
            assert math.isnan(row.reliability)


@pytest.mark.parametrize("case", range(100))
def test_rstar_reference(case):
    rng = np.random.default_rng(7000 + case)
    n = int(rng.integers(2, 30))
    a, b = np.round(rng.normal(size=(2, n)), int(rng.integers(0, 3)))
    target = float(rng.choice([0, 0.5, 0.8, 0.9, 1]))
    minimum = int(rng.integers(1, n * (n - 1) // 2 + 2))
    expected = _scalar_rstar(list(a), list(b), target, minimum)
    actual = ratio_for_reliability(a, b, target, minimum)
    if expected is None:
        assert actual.ratio is None and actual.pairs is None
    else:
        assert actual.ratio == pytest.approx(expected, rel=1e-12)
        row = ordering_reliability(a, b, actual.ratio).iloc[0]
        assert row.pairs == actual.pairs >= minimum
        assert row.reliability == actual.reliability >= target


def test_reliability_ties_and_empty():
    # pair (0, 1) measured tie, pair (1, 2) prediction tie: only pair (0, 2) enters
    table = ordering_reliability([1, 1, 2], [0, 1, 1], [1, 5, 11])
    assert table.pairs.tolist() == [1, 1, 0]
    assert table.reliability.iloc[0] == 1 and math.isnan(table.reliability.iloc[2])
    assert ordering_reliability([1, 2], [3, 3], 1).pairs.iloc[0] == 0
    assert ratio_for_reliability([1, 2], [3, 3], 0.5, 1).ratio is None   # empty grid
    assert ratio_for_reliability([1, 1, 1], [1, 2, 3], 0, 1).ratio is None
    # P = 1 not reached: the pair with the largest predicted ratio is discordant
    a, b = [0, 1, 2], [2, 0, 1]
    assert ratio_for_reliability(a, b, 1.0, 1).ratio is None
    assert ratio_for_reliability(a, b, 0.3, 1).ratio is None
    assert ratio_for_reliability(a, b, 0.0, 1).ratio == 1.0
    assert ratio_for_reliability([0, 1, 2], [0, 1, 2], 1.0, 4).ratio is None   # min_pairs above total
    result = ratio_for_reliability([0, 1, 2], [0, 1, 3], 1.0, 1)
    assert result.ratio == 1.0 and result.pairs == 3 and result.reliability == 1
    # the minimum-pairs rule applies to the inclusive count: levels 1 and 10 hold the
    # three pairs (share 2/3), level 100 holds one concordant pair
    assert ratio_for_reliability([0, 1, 2], [0, 2, 1], 1.0, 2).ratio is None
    assert ratio_for_reliability([0, 1, 2], [0, 2, 1], 1.0, 1).ratio == pytest.approx(100.0)
    assert ratio_for_reliability([0, 1, 2], [0, 2, 1], 0.5, 2).ratio == 1.0


def test_rstar_tied_ratios_form_one_candidate():
    # predicted gaps: 1, 1 (one right, one wrong) and 2 (right)
    a, b = [0, 2, 1], [0, 1, 2]
    assert ratio_for_reliability(a, b, 1.0, 1).ratio == pytest.approx(100)
    result = ratio_for_reliability(a, b, 0.6, 1)
    assert result.ratio == 1.0 and result.pairs == 3
    assert ordering_reliability(a, b, 10).reliability.iloc[0] == pytest.approx(2 / 3)
    # four tests, predicted gaps 1 (x2: one wrong, one right), 2, 3 (x2) and 4, all right:
    # a per-pair scan inside the tied group at gap 1 could start after the wrong
    # pair (share 1); the whole group gives 5/6, so r*(0.9) is 100
    a, b = [0, 1, 2, 3], [0, -1, 2, 3]
    table = ordering_reliability(a, b, [10, 100, 1000])
    assert table.pairs.tolist() == [6, 4, 3] and table.reliability.tolist() == [5 / 6, 1, 1]
    result = ratio_for_reliability(a, b, 0.9, 1)
    assert result.ratio == pytest.approx(100) and result.pairs == 4


def test_reliability_scale_and_validation():
    rng = np.random.default_rng(31)
    a, b = rng.uniform(1, 7, size=(2, 50))
    left = ordering_reliability(10 ** a, 10 ** b, [1, 2, 5], scale="life")
    right = ordering_reliability(a, b, [1, 2, 5])
    assert left[["pairs", "concordant", "discordant"]].equals(right[["pairs", "concordant", "discordant"]])
    assert ratio_for_reliability(10 ** a, 10 ** b, 0.9, 5, scale="life").ratio == \
        pytest.approx(ratio_for_reliability(a, b, 0.9, 5).ratio)
    for ratio in (0.5, np.nan, np.inf, -1):
        with pytest.raises(ValueError):
            ordering_reliability([1, 2], [1, 2], ratio)
    with pytest.raises(ValueError):
        ordering_reliability([1, 2], [1, 2], [[1, 2]])
    for kwargs in ({"reliability": 1.5}, {"reliability": -0.1}, {"reliability": np.nan},
                   {"reliability": 0.9, "min_pairs": 0}, {"reliability": 0.9, "min_pairs": True}):
        with pytest.raises(ValueError):
            ratio_for_reliability([1, 2], [1, 2], **kwargs)
    with pytest.raises(ValueError):
        ordering_reliability([1, 2], [1, 2], 1, n_boot=0)
    with pytest.raises(ValueError):
        ratio_for_reliability([1, 2], [1, 2], 0.9, 1, groups=[1], n_boot=5)


def test_reliability_cluster_bootstrap_matches_manual():
    a = [0, 1, 2, 4, 5, 3, 6]
    b = [0, 2, 1, 4, 3, 3.5, 7]
    groups = ["a", "a", "b", "c", "c", "d", "d"]
    clusters = [np.array([0, 1]), np.array([2]), np.array([3, 4]), np.array([5, 6])]
    ratios = [1, 3]
    rng, values, rstars, undefined = np.random.default_rng(11), [[], []], [], 0
    for _ in range(200):
        idx = np.concatenate([clusters[k] for k in rng.integers(4, size=4)])
        x, y = list(np.array(a, float)[idx]), list(np.array(b, float)[idx])
        for k, ratio in enumerate(ratios):
            C, D = _scalar_reliability(x, y, ratio)
            if C + D:
                values[k].append(C / (C + D))
        r = _scalar_rstar(x, y, 0.8, 2)
        if r is None:
            undefined += 1
        else:
            rstars.append(r)
    table = ordering_reliability(a, b, ratios, groups=groups, n_boot=200, seed=11)
    for k in range(2):
        low, high = np.quantile(values[k], [0.025, 0.975])
        assert table.low.iloc[k] == pytest.approx(low) and table.high.iloc[k] == pytest.approx(high)
    result = ratio_for_reliability(a, b, 0.8, 2, groups=groups, n_boot=200, seed=11)
    low, median, high = np.quantile(rstars, [0.025, 0.5, 0.975])
    assert (result.low, result.median, result.high) == pytest.approx((low, median, high))
    assert result.n_undefined == undefined
    assert ordering_reliability(a, b, 1, n_boot=20, seed=3).equals(
        ordering_reliability(a, b, 1, n_boot=20, seed=3))
    none = ordering_reliability([1, 1], [0, 1], 1, n_boot=10)
    assert math.isnan(none.low.iloc[0]) and math.isnan(none.high.iloc[0])
    undefined_all = ratio_for_reliability([1, 1], [0, 1], 0.5, 1, n_boot=10)
    assert undefined_all.ratio is None and undefined_all.low is None and undefined_all.n_undefined == 10


def test_standalone_reliability():
    path = ROOT / "simple" / "ratio_gated_kendall.py"
    spec = importlib.util.spec_from_file_location("standalone_r", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(8)
    a, b = np.round(rng.normal(size=(2, 30)), 1)
    rows = module.ordering_reliability(a, b, [1, 1.5, 4])
    table = ordering_reliability(a, b, [1, 1.5, 4])
    assert [r["pairs"] for r in rows] == table.pairs.tolist()
    assert [r["reliability"] for r in rows] == table.reliability.tolist()
    for target in (0.6, 0.9, 1):
        assert module.ratio_for_reliability(a, b, target, 5) == ratio_for_reliability(a, b, target, 5).ratio


def test_cli_reliability(tmp_path, capsys):
    from rgkendall import cli
    columns = [str(EXAMPLE), "--true", "log10N_measured", "--pred", "log10N_predicted"]
    frame = pd.read_csv(EXAMPLE)
    out = tmp_path / "rel.csv"
    cli.main(["reliability"] + columns + ["--ratios", "1", "2", "--out", str(out)])
    table = pd.read_csv(out)
    expected = ordering_reliability(frame.log10N_measured, frame.log10N_predicted, [1, 2])
    assert table.pairs.tolist() == expected.pairs.tolist()
    cli.main(["reliability"] + columns + ["--ratios", "2", "--groups", "source", "--n-boot", "30"])
    printed = capsys.readouterr().out
    assert printed.splitlines()[0] == "ratio,pairs,concordant,discordant,reliability,low,high"
    cli.main(["rstar"] + columns + ["--reliability", "0.9", "--min-pairs", "50"])
    result = json.loads(capsys.readouterr().out)
    assert result["ratio"] == ratio_for_reliability(frame.log10N_measured, frame.log10N_predicted, 0.9).ratio
    assert result["low"] is None
    with pytest.raises(SystemExit):
        cli.main(["rstar"] + columns + ["--reliability", "2"])
    with pytest.raises(SystemExit):
        cli.main(["reliability"] + columns + ["--ratios", "0.5"])


def test_cli_help_lists_commands():
    result = subprocess.run([sys.executable, "-m", "rgkendall.cli", "--help"],
                            capture_output=True, text=True, check=True)
    for command in ("tau", "gstar", "curve", "reliability", "rstar"):
        assert command in result.stdout


# Values of the article (111 tests). The supplementary table is not distributed with
# the package: set RGK_SUPPLEMENT to its path (relative paths are read from the
# repository root); the test is skipped when the file is absent.
SUPPLEMENT = Path(os.environ.get("RGK_SUPPLEMENT", "Supplementary_111_tests.csv"))
if not SUPPLEMENT.is_absolute():
    SUPPLEMENT = ROOT / SUPPLEMENT


@pytest.mark.skipif(not SUPPLEMENT.is_file(), reason="supplementary table absent (set RGK_SUPPLEMENT)")
def test_article_values():
    frame = pd.read_csv(SUPPLEMENT)
    y, p = frame["log10N_measured"], frame["log10N_M0_matched_R"]
    table = ordering_reliability(y, p, [1, 1.1, 1.25, 1.5, 2, 3])
    assert len(frame) == 111
    assert table.pairs.tolist() == [6032, 5679, 5195, 4574, 3599, 2483]
    assert table.reliability.round(3).tolist() == [0.829, 0.846, 0.871, 0.898, 0.942, 0.976]
    expected = {0.80: (1.0, 6032, (1.000, 1.136)), 0.90: (1.5225, 4500, (1.045, 2.018)),
                0.95: (2.1511, 3380, (1.548, 27.138)), 0.99: (40.4411, 74, (2.474, 40.441)),
                1.00: (40.4411, 74, (3.011, 40.441))}
    for target, (ratio, pairs, interval) in expected.items():
        result = ratio_for_reliability(y, p, target, 50, groups=frame["source"],
                                       n_boot=2000, seed=20261126)
        assert (round(result.ratio, 4), result.pairs) == (ratio, pairs)
        assert (round(result.low, 3), round(result.high, 3)) == interval
    assert ratio_for_reliability(y, p, 1.0, 50).reliability == 1
    result = ratio_for_reliability(y, p, 0.99, 100)
    assert (round(result.ratio, 2), result.pairs) == (27.66, 115)
    assert ratio_for_reliability(y, p, 1.0, 100).ratio is None
    boot = ordering_reliability(y, p, 2, groups=frame["source"], n_boot=2000, seed=20261126)
    assert (round(boot.low.iloc[0], 3), round(boot.high.iloc[0], 3)) == (0.900, 0.979)


def test_brute_force_scale_errors():
    from rgkendall.core import _brute_force
    with pytest.raises(ValueError):
        _brute_force([1.0, 2.0], [1.0, 2.0], scale="ln")
    with pytest.raises(ValueError):
        _brute_force([1.0, -2.0], [1.0, 2.0], scale="life")
    assert _brute_force([10.0, 100.0], [10.0, 100.0], scale="life").tau == 1.0
