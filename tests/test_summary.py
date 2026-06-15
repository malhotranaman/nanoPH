import numpy as np

from phlatent.topology import FEATURE_NAMES, N_FEATURES, barcode_summary, compute_vr, summarize_many


def _circle(n=80, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[np.cos(t), np.sin(t)] + 0.03 * rng.standard_normal((n, 2))


def test_feature_names_length_41():
    assert len(FEATURE_NAMES) == 41 == N_FEATURES
    assert len(set(FEATURE_NAMES)) == 41  # all distinct


def test_summary_shape_and_finite():
    dgms = compute_vr(_circle(), maxdim=1)
    v = barcode_summary(dgms)
    assert v.shape == (41,)
    assert np.isfinite(v).all()


def test_empty_and_singleton_diagrams_are_safe():
    # only the essential H0 bar, empty H1
    v = barcode_summary([np.array([[0.0, np.inf]]), np.empty((0, 2))])
    assert v.shape == (41,) and np.isfinite(v).all()
    # totally empty
    v0 = barcode_summary([np.empty((0, 2)), np.empty((0, 2))])
    assert np.allclose(v0, 0.0)


def test_circle_loop_dominates_blob():
    rng = np.random.default_rng(2)
    blob = 0.5 * rng.standard_normal((80, 2))
    vc = barcode_summary(compute_vr(_circle(), maxdim=1))
    vb = barcode_summary(compute_vr(blob, maxdim=1))
    i = FEATURE_NAMES.index("h1_pers_max")
    assert vc[i] > vb[i]  # the circle's loop is the most persistent feature


def test_scale_equivariance_of_births_deaths():
    # VR filtration scales linearly with the point cloud; total H0 persistence should ~double
    pts = _circle()
    v1 = barcode_summary(compute_vr(pts, maxdim=1))
    v2 = barcode_summary(compute_vr(2 * pts, maxdim=1))
    i = FEATURE_NAMES.index("h0_death_sum")
    assert np.isclose(v2[i], 2 * v1[i], rtol=1e-3)


def test_summarize_many():
    dgms = compute_vr(_circle(), maxdim=1)
    M = summarize_many([dgms, dgms, dgms])
    assert M.shape == (3, 41)
