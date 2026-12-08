import numpy as np
import pytest

import adore_doe as ad
from adore_doe.optimize.goals import (Bounds, Fixed, Free, Maximize, Minimize, Range, Target, composite, resolve)


def d_of(goal, y, lo=0.0, hi=10.0):
    return resolve(goal, lo, hi).d(np.asarray(y, float))


# ------------------------------------------------------------------ individual desirabilities
def test_maximize_ramp_and_shape():
    g = Maximize(low=0.0, target=10.0)
    assert np.allclose(d_of(g, [-3, 0, 2.5, 5, 10, 14]), [0, 0, 0.25, 0.5, 1, 1])
    assert np.allclose(d_of(Maximize(low=0, target=10, shape=2), [5]), [0.25])          # (0.5)^2
    assert np.allclose(d_of(Maximize(low=0, target=10, shape=0.5), [4]), [np.sqrt(0.4)])


def test_minimize_is_the_mirror_image():
    g = Minimize(target=2.0, high=12.0)
    assert np.allclose(d_of(g, [-1, 2, 7, 12, 20]), [1, 1, 0.5, 0, 0])
    assert np.allclose(d_of(Minimize(target=0, high=10, shape=3), [5]), [0.125])


def test_target_band_is_value_plus_minus_tolerance_not_an_equality():
    g = Target(value=5.0, tol=1.0)
    assert np.allclose(d_of(g, [3.9, 4.0, 4.5, 5.0, 5.5, 6.0, 6.1]), [0, 0, 0.5, 1, 0.5, 0, 0])
    r = resolve(g, 0, 10)
    assert r.acceptable(np.array([4.0, 5.0, 6.0, 6.01])).tolist() == [True, True, True, False]
    assert r.has_desirability and r.weight == 1.0


def test_bounds_are_hard_constraints_without_desirability():
    r = resolve(Bounds(low=2.0, high=8.0), 0.0, 10.0)
    assert not r.has_desirability
    assert r.d(np.array([1.0, 2.0, 5.0, 8.0, 9.0])).tolist() == [0, 1, 1, 1, 0]
    assert np.allclose(r.violation(np.array([1.0, 5.0, 9.0])), [0.1, 0, 0.1])         # scaled by the auto range (10)
    one_sided = resolve(Bounds(high=3.0), 0.0, 10.0)
    assert one_sided.acceptable(np.array([-100.0, 3.0, 3.1])).tolist() == [True, True, False]


def test_auto_scaling_fills_missing_limits_from_the_predicted_range():
    r = resolve(Maximize(), 2.0, 12.0)                    # "as large as possible": low = predicted min, target = predicted max
    assert (r.lo, r.tgt) == (2.0, 12.0) and np.isclose(r.d(np.array([7.0]))[0], 0.5)
    m = resolve(Minimize(), 2.0, 12.0)
    assert (m.tgt, m.hi) == (2.0, 12.0) and np.isclose(m.d(np.array([7.0]))[0], 0.5)
    half = resolve(Maximize(low=5.0), 2.0, 12.0)           # only the acceptable floor given
    assert (half.lo, half.tgt) == (5.0, 12.0)
    with pytest.raises(ad.DesignError, match="low"):
        resolve(Maximize(low=15.0), 2.0, 12.0)


def test_violation_is_zero_inside_and_scaled_outside_so_the_optimiser_has_a_direction():
    r = resolve(Maximize(low=0.0, target=10.0), 0, 10)
    assert np.allclose(r.violation(np.array([-5.0, 0.0, 3.0, 12.0])), [0.5, 0, 0, 0])
    t = resolve(Target(5.0, 1.0), 0, 10)
    assert np.allclose(t.violation(np.array([3.0, 4.0, 5.0, 6.0, 7.0])), [0.5, 0, 0, 0, 0.5])      # band [4, 6], scale 2
    mi = resolve(Minimize(target=0.0, high=4.0), 0, 10)
    assert np.allclose(mi.violation(np.array([-1.0, 4.0, 6.0])), [0, 0, 0.5])


# ------------------------------------------------------------------ composite desirability
def test_composite_is_the_weighted_geometric_mean_and_zero_if_any_goal_fails():
    cols = np.array([[0.5, 1.0], [0.25, 0.25], [0.0, 1.0], [1.0, 1.0]])
    assert np.allclose(composite(None, [1, 1], cols), [np.sqrt(0.5), 0.25, 0.0, 1.0])
    assert np.allclose(composite(None, [2, 1], cols[:1]), [0.5 ** (2 / 3)])             # importance weights
    assert np.allclose(composite(None, [3, 1], cols[:1, ::-1]), [0.5 ** (1 / 4)])
    assert composite(None, [], np.zeros((3, 0))).tolist() == [1, 1, 1]                    # no objective: nothing lost


# ------------------------------------------------------------------ validation of user input
def test_goal_and_role_validation():
    for bad in (lambda: Maximize(low=5, target=5), lambda: Minimize(target=5, high=2), lambda: Target(1.0, 0.0),
                lambda: Target(float("nan"), 1.0), lambda: Bounds(), lambda: Bounds(low=3, high=1),
                lambda: Maximize(weight=0), lambda: Maximize(shape=-1), lambda: Fixed(float("inf")),
                lambda: Range(3, 3), lambda: Range(0, 1, goal="max")):
        with pytest.raises(ad.DesignError):
            bad()
    assert isinstance(Free(), Free) and Fixed(3.0).value == 3.0 and Range(1, 2, goal=Minimize()).goal.target is None
    with pytest.raises(ad.DesignError):
        resolve("maximize", 0, 1)
