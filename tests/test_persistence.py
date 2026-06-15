import numpy as np
import pytest

from phlatent.topology.persistence import compute_vr, finite_diagrams, strip_infinite


def _noisy_circle(n=80, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[np.cos(t), np.sin(t)] + noise * rng.standard_normal((n, 2))


def test_circle_has_one_prominent_loop():
    dgms = compute_vr(_noisy_circle(), metric="euclidean", maxdim=1)
    h1 = strip_infinite(dgms[1])
    assert h1.shape[0] >= 1
    pers = h1[:, 1] - h1[:, 0]
    # the dominant loop is much longer-lived than any noise loop
    assert pers.max() > 1.0


def test_blob_has_no_prominent_loop():
    rng = np.random.default_rng(1)
    blob = 0.5 * rng.standard_normal((80, 2))
    dgms = compute_vr(blob, metric="euclidean", maxdim=1)
    h1 = strip_infinite(dgms[1])
    max_pers = (h1[:, 1] - h1[:, 0]).max() if h1.shape[0] else 0.0
    # circle's dominant loop (>1.0) dwarfs the blob's longest noise loop
    assert max_pers < 0.8


def test_h0_has_one_infinite_bar():
    dgms = compute_vr(_noisy_circle(), maxdim=1)
    h0 = dgms[0]
    assert np.isinf(h0[:, 1]).sum() == 1  # exactly one essential connected component
    assert np.isfinite(strip_infinite(h0)[:, 1]).all()


def test_cosine_metric_runs():
    dgms = compute_vr(_noisy_circle(), metric="cosine", maxdim=1)
    assert len(dgms) == 2


def test_finite_diagrams_strips_all():
    dgms = compute_vr(_noisy_circle(), maxdim=1)
    for d in finite_diagrams(dgms):
        assert np.isfinite(d).all()


def test_compute_vr_input_validation():
    with pytest.raises(ValueError):
        compute_vr(np.zeros((1, 3)))  # need >= 2 points
    with pytest.raises(ValueError):
        compute_vr(np.zeros((5, 3, 2)))  # must be 2D
