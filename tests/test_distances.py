import numpy as np

from phlatent.topology import compute_vr
from phlatent.topology.distances import bottleneck, trajectory_velocity, wasserstein


def _circle(scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    return scale * np.c_[np.cos(t), np.sin(t)] + 0.02 * rng.standard_normal((60, 2))


def test_self_distance_is_zero():
    dgms = compute_vr(_circle(), maxdim=1)
    assert wasserstein(dgms[1], dgms[1]) == 0.0
    assert bottleneck(dgms[1], dgms[1]) == 0.0


def test_distance_symmetry_and_nonneg():
    a = compute_vr(_circle(1.0), maxdim=1)[1]
    b = compute_vr(_circle(2.0), maxdim=1)[1]
    d_ab, d_ba = wasserstein(a, b), wasserstein(b, a)
    assert d_ab > 0 and np.isclose(d_ab, d_ba)


def test_empty_diagram_is_handled():
    a = compute_vr(_circle(), maxdim=1)[1]
    assert wasserstein(a, np.empty((0, 2))) >= 0.0


def test_trajectory_velocity_length():
    seq = [compute_vr(_circle(s), maxdim=1) for s in (1.0, 1.5, 2.0)]
    vels = trajectory_velocity(seq, hom_deg=1)
    assert vels.shape == (2,) and (vels >= 0).all()
