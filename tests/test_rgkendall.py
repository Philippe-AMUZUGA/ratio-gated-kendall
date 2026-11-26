import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from rgkendall import tau_g, tau_curve, g_star, bootstrap_ci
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


def test_brute_force_scale_errors():
    from rgkendall.core import _brute_force
    with pytest.raises(ValueError):
        _brute_force([1.0, 2.0], [1.0, 2.0], scale="ln")
    with pytest.raises(ValueError):
        _brute_force([1.0, -2.0], [1.0, 2.0], scale="life")
    assert _brute_force([10.0, 100.0], [10.0, 100.0], scale="life").tau == 1.0
