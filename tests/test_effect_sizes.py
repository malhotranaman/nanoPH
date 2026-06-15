"""Guards for the effect-size additions to analysis.stats."""
import numpy as np

from phlatent.analysis.stats import (
    bootstrap_effect_ci,
    cliffs_delta,
    cohens_d,
    energy_distance,
    hedges_g,
    mahalanobis_effect,
)

rng = np.random.default_rng(0)


def test_cohens_d_identical_and_known_shift():
    x = rng.normal(0, 1, 2000)
    assert abs(cohens_d(x, x)) < 1e-9
    a = rng.normal(2.0, 1.0, 4000)
    b = rng.normal(0.0, 1.0, 4000)
    assert abs(cohens_d(a, b) - 2.0) < 0.15          # ~ (mean diff)/sd = 2
    assert cohens_d(a, b) > 0 and cohens_d(b, a) < 0  # direction-signed


def test_hedges_g_shrinks_toward_zero_small_n():
    a, b = rng.normal(1, 1, 6), rng.normal(0, 1, 6)
    d, g = cohens_d(a, b), hedges_g(a, b)
    assert np.sign(g) == np.sign(d) and abs(g) < abs(d)


def test_cliffs_delta_bounds_and_extremes():
    a, b = np.arange(10.0), np.arange(10.0)
    assert abs(cliffs_delta(a, b)) < 1e-9                       # identical -> 0
    assert np.isclose(cliffs_delta(np.arange(10, 20.0), np.arange(10.0)), 1.0)   # fully greater
    assert np.isclose(cliffs_delta(np.arange(10.0), np.arange(10, 20.0)), -1.0)  # fully less
    d = cliffs_delta(rng.normal(0, 1, 50), rng.normal(0, 1, 50))
    assert -1.0 <= d <= 1.0


def test_energy_distance_nonneg_identical_zero_separated_positive():
    A = rng.normal(0, 1, (40, 5))
    assert energy_distance(A, A) < 1e-9
    B = rng.normal(8.0, 1, (40, 5))
    assert energy_distance(A, B) > 1.0
    assert energy_distance(A, B) >= 0.0


def test_mahalanobis_effect_nonneg_and_zero_for_equal_means():
    A = rng.normal(0, 1, (60, 4))
    B = rng.normal(0, 1, (60, 4))
    assert mahalanobis_effect(A, A) < 1e-6
    C = A + np.array([5.0, 0, 0, 0])
    assert mahalanobis_effect(A, C) > mahalanobis_effect(A, B)


def test_bootstrap_effect_ci_brackets_point():
    a, b = rng.normal(1, 1, 200), rng.normal(0, 1, 200)
    point, lo, hi = bootstrap_effect_ci(a, b, fn=cohens_d, n_boot=300, seed=1)
    assert lo <= point <= hi
    # multivariate effect size also works (resamples rows)
    A, B = rng.normal(0, 1, (40, 5)), rng.normal(3, 1, (40, 5))
    p2, lo2, hi2 = bootstrap_effect_ci(A, B, fn=energy_distance, n_boot=200, seed=1)
    assert lo2 <= p2 <= hi2 and lo2 >= 0.0
