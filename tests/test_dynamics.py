import numpy as np
import pandas as pd

from phlatent.analysis import dynamics as dyn
from phlatent.topology import compute_vr


def test_holm_bonferroni_ge_raw_and_bounded():
    raw = [0.01, 0.04, 0.03, 0.5]
    adj = dyn.holm_bonferroni(raw)
    assert all(a >= r - 1e-9 for a, r in zip(adj, raw))
    assert all(0.0 <= a <= 1.0 for a in adj)


def test_holm_bonferroni_smallest_scaled_by_m():
    adj = dyn.holm_bonferroni([0.01, 0.02, 0.03, 0.04])
    assert np.isclose(adj[0], 0.04)  # smallest p * m


def test_global_filtration_range():
    d = [[np.array([[0.0, 1.0], [0.0, 3.0]]), np.array([[0.2, 0.8]])]]
    start, stop = dyn.global_filtration_range(d, q=100.0)
    assert start == 0.0 and stop >= 3.0 - 1e-9


def test_change_step_finds_largest_jump():
    assert dyn.change_step([0.0, 0.1, 2.0, 2.1], [0, 5, 10, 15]) == 10


def test_temporal_alignment_lead_lag():
    a = dyn.temporal_alignment([0, 0, 1, 1], [0, 0, 0, 1], [0, 1, 2, 3])
    assert a["topo_change_step"] == 2 and a["behavior_change_step"] == 3 and a["lead_lag_steps"] == -1


def test_run_velocity_length_and_nonneg():
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = lambda s: s * np.c_[np.cos(t), np.sin(t)]
    dbs = {0: compute_vr(circle(1.0), maxdim=1), 50: compute_vr(circle(2.0), maxdim=1)}
    steps, vels = dyn.run_velocity(dbs, hom_deg=1)
    assert steps.tolist() == [50] and vels[0] >= 0.0


def test_trajectory_with_ci_shapes():
    rows = [{"run": "helpful", "condition": "harmful", "layer": 5, "step": step, "h1_n_bars": step + 0.1 * j}
            for step in (0, 50) for j in range(8)]
    df = pd.DataFrame(rows)
    steps, mean, lo, hi = dyn.trajectory_with_ci(df, "h1_n_bars", "helpful", "harmful", 5, n_boot=200)
    assert steps.tolist() == [0, 50] and len(mean) == 2
    assert (lo <= mean + 1e-9).all() and (mean <= hi + 1e-9).all()
