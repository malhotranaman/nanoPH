"""Guards for analysis.divergence (KL / symmetric KL / JS on output distributions)."""
import numpy as np

from phlatent.analysis.divergence import js, kl, symmetric_kl

rng = np.random.default_rng(0)


def _rand_dist(n, v):
    p = rng.random((n, v)) + 1e-3
    return p / p.sum(axis=1, keepdims=True)


def test_identical_is_zero():
    p = _rand_dist(5, 8)
    assert np.allclose(kl(p, p), 0.0, atol=1e-9)
    assert np.allclose(js(p, p), 0.0, atol=1e-9)
    assert np.allclose(symmetric_kl(p, p), 0.0, atol=1e-9)


def test_kl_nonneg_and_js_symmetric_bounded():
    p, q = _rand_dist(7, 10), _rand_dist(7, 10)
    assert np.all(kl(p, q) >= -1e-9)
    assert np.allclose(js(p, q), js(q, p), atol=1e-12)          # symmetric
    d = js(p, q)
    assert np.all(d >= -1e-9) and np.all(d <= 1.0 + 1e-9)        # bounded in [0,1] bits


def test_symmetric_kl_is_symmetric():
    p, q = _rand_dist(4, 6), _rand_dist(4, 6)
    assert np.allclose(symmetric_kl(p, q), symmetric_kl(q, p), atol=1e-12)


def test_unnormalised_input_is_renormalised():
    p = _rand_dist(3, 5)
    assert np.allclose(js(p, p * 7.0), 0.0, atol=1e-9)          # scaling a row must not matter


def test_disjoint_supports_give_max_js():
    p = np.array([[1.0, 0.0, 0.0, 0.0]])
    q = np.array([[0.0, 0.0, 0.0, 1.0]])
    assert np.isclose(js(p, q)[0], 1.0, atol=1e-6)              # fully disjoint -> 1 bit
