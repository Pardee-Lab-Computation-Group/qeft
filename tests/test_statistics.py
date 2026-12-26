"""
The two statistical helpers every figure in the paper depends on.

`compute_paired_stats` produces the paired QLoRA/full ratio and its interval, and
backs Figures 2, 3, S1 and 10 and the arm-decomposition figure; `_seed_ci_halfwidth`
produces the per-metric seed interval drawn as the error bars of Figures 6 and S4.
Both encode a sign and denominator convention that nothing else pins, so a silent
change to either moves published numbers without failing anything.

Contents
--------
* `test_paired_*`   -- direction, geometric mean, invariance, degenerate input.
* `test_paired_stats_assumes_exactly_three_pairs` -- pins a hardcoded `sqrt(3)`.
* `test_seed_ci_*`  -- per-metric half-widths, the n=3 t-multiplier, NaN handling.

All expected values are derived in the test from the closed form rather than pasted, so
a failure points at the behaviour and not at a stale literal.
"""

import numpy as np
import pytest
from scipy import stats

from _analysis.figure_publication import _seed_ci_halfwidth
from _analysis.finetuning_perf_analysis import T_CRIT, compute_paired_stats


# ---------------------------------------------------------------------------
# compute_paired_stats
# ---------------------------------------------------------------------------

def test_paired_stats_ratio_is_qlora_over_full():
    """The published ratio is QLoRA / full, in that order.

    A QLoRA arm that scores higher must give a ratio above 1. Inverting the
    denominator flips the direction of every reported ratio while leaving every
    other test green, so the orientation is pinned here explicitly.
    """
    geo, _, _, _ = compute_paired_stats([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert geo == pytest.approx(2.0)


def test_paired_stats_identical_arms_give_unit_ratio_and_zero_width():
    vals = [0.7, 0.8, 0.9]
    geo, half, lower, upper = compute_paired_stats(vals, vals)
    assert geo == pytest.approx(1.0)
    assert half == pytest.approx(0.0, abs=1e-12)
    assert lower == pytest.approx(1.0)
    assert upper == pytest.approx(1.0)


def test_paired_stats_is_geometric_not_arithmetic():
    """Ratios of 1/2 and 2 average to 1, not to 1.25.

    This is the property that makes the ratio direction-invariant, and the reason the
    performance ratios use a geometric mean while the compute percentages use an
    arithmetic mean: they are two different estimands.
    """
    geo, _, _, _ = compute_paired_stats([2.0, 1.0, 1.0], [1.0, 2.0, 1.0])
    assert geo == pytest.approx(1.0)


def test_paired_stats_is_invariant_to_the_units_of_the_metric():
    full = [0.40, 0.50, 0.60]
    qlora = [0.38, 0.47, 0.57]
    base = compute_paired_stats(full, qlora)
    scaled = compute_paired_stats([x * 100 for x in full], [x * 100 for x in qlora])
    for a, b in zip(base, scaled):
        assert a == pytest.approx(b)


def test_paired_stats_interval_brackets_the_point_estimate():
    geo, half, lower, upper = compute_paired_stats([1.0, 1.1, 0.9], [0.8, 1.0, 1.3])
    assert lower < geo < upper
    assert half == pytest.approx((upper - lower) / 2)


def test_paired_stats_matches_the_closed_form():
    full = np.array([0.52, 0.61, 0.58])
    qlora = np.array([0.49, 0.55, 0.57])

    logs = np.log(qlora / full)
    expected_geo = np.exp(np.mean(logs))
    se = np.std(logs, ddof=1) / np.sqrt(3)
    expected_lower = np.exp(np.mean(logs) - T_CRIT * se)
    expected_upper = np.exp(np.mean(logs) + T_CRIT * se)

    geo, _, lower, upper = compute_paired_stats(full, qlora)
    assert geo == pytest.approx(expected_geo)
    assert lower == pytest.approx(expected_lower)
    assert upper == pytest.approx(expected_upper)


def test_t_multiplier_is_the_three_seed_one():
    """n = 3 replicates, df = 2, so the multiplier is 4.303 and intervals are wide.

    The constant is pinned so that a change of convention cannot pass unnoticed.
    """
    assert T_CRIT == pytest.approx(stats.t.ppf(0.975, df=2))
    assert T_CRIT == pytest.approx(4.3027, abs=1e-4)


def test_paired_stats_assumes_exactly_three_pairs():
    """The standard error divides by a hardcoded sqrt(3), not by sqrt(n).

    Every call site passes the three published seeds, so this is correct as used. It is
    pinned because the failure mode is silent: with n != 3 the function returns an
    interval of the wrong width and no error. Widen this test if the function is ever
    generalised -- do not simply pass it more values.
    """
    four = [1.0, 2.0, 1.0, 2.0]
    _, half_four, _, _ = compute_paired_stats(four, [1.0, 1.0, 1.0, 1.0])

    logs = np.log(np.array([1.0, 1.0, 1.0, 1.0]) / np.array(four))
    se_wrong = np.std(logs, ddof=1) / np.sqrt(3)   # what the function does
    se_right = np.std(logs, ddof=1) / np.sqrt(4)   # what n = 4 would require
    assert se_wrong != pytest.approx(se_right)

    centre = np.mean(logs)
    expected = (np.exp(centre + T_CRIT * se_wrong) - np.exp(centre - T_CRIT * se_wrong)) / 2
    assert half_four == pytest.approx(expected)


# ---------------------------------------------------------------------------
# _seed_ci_halfwidth
# ---------------------------------------------------------------------------

def test_seed_ci_returns_one_half_width_per_metric():
    seed_values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    out = _seed_ci_halfwidth(seed_values)
    assert out.shape == (2,)


def test_seed_ci_is_zero_when_every_seed_agrees():
    seed_values = np.array([[5.0], [5.0], [5.0]])
    assert _seed_ci_halfwidth(seed_values)[0] == pytest.approx(0.0, abs=1e-12)


def test_seed_ci_matches_the_closed_form_at_three_seeds():
    col = np.array([0.80, 0.84, 0.91])
    out = _seed_ci_halfwidth(col.reshape(-1, 1))
    expected = stats.t.ppf(0.975, df=2) * np.std(col, ddof=1) / np.sqrt(3)
    assert out[0] == pytest.approx(expected)


def test_seed_ci_scales_with_the_metric():
    col = np.array([1.0, 2.0, 3.0])
    one = _seed_ci_halfwidth(col.reshape(-1, 1))[0]
    ten = _seed_ci_halfwidth((col * 10).reshape(-1, 1))[0]
    assert ten == pytest.approx(one * 10)


def test_seed_ci_is_nan_with_fewer_than_two_finite_seeds():
    """A single finite seed has no spread to report, and must not report zero.

    Zero would draw a figure with no error bar, which reads as a precise measurement.
    """
    assert np.isnan(_seed_ci_halfwidth(np.array([[1.0], [np.nan], [np.nan]]))[0])
    assert np.isnan(_seed_ci_halfwidth(np.array([[np.nan], [np.nan], [np.nan]]))[0])


def test_seed_ci_ignores_non_finite_seeds_rather_than_poisoning_the_column():
    """One NaN seed must not turn the whole metric into NaN.

    Non-finite seeds are dropped before the half-width is computed, so a missing seed
    narrows n rather than turning the column into NaN. Layer-wise CKA values are not
    finite everywhere, so this path is exercised by real input.
    """
    with_nan = np.array([[1.0], [2.0], [np.nan]])
    without = np.array([[1.0], [2.0]])
    assert _seed_ci_halfwidth(with_nan)[0] == pytest.approx(_seed_ci_halfwidth(without)[0])
    assert np.isfinite(_seed_ci_halfwidth(with_nan)[0])


def test_seed_ci_widens_as_the_confidence_level_rises():
    col = np.array([[1.0], [2.0], [4.0]])
    assert _seed_ci_halfwidth(col, ci=0.99)[0] > _seed_ci_halfwidth(col, ci=0.95)[0]
