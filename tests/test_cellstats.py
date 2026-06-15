"""Guards for analysis.cellstats: aggregation, the U statistic + trajectory permutation, directions,
and the checkpoint-order early-shock null."""
import numpy as np
import pandas as pd

from phlatent.analysis import cellstats as cs

rng = np.random.default_rng(0)


def _summary_df():
    """Two cells (runs a, b), B=4 subsamples each, two fake features."""
    rows = []
    for run, base in [("a", 0.0), ("b", 10.0)]:
        for j in range(4):
            rows.append({"run": run, "step": 0, "condition": "X", "layer": 1,
                         "subsample": j, "f0": base + j, "f1": base - j})
    return pd.DataFrame(rows)


def test_aggregate_cells_one_row_per_cell_with_means():
    cells = cs.aggregate_cells(_summary_df(), feature_names=["f0", "f1"])
    assert len(cells) == 2
    a = cells[cells.run == "a"].iloc[0]
    assert np.isclose(a.f0, 1.5) and np.isclose(a.f1, -1.5) and a.n_sub == 4


def _sep_groups(noise=1e-3):
    """3 objectives x 3 replicate (T=4,k=2) trajectories at well-separated levels."""
    levels = {"H": 0.0, "S": 5.0, "M": 10.0}
    g = {}
    for o, lv in levels.items():
        g[o] = [np.full((4, 2), lv) + rng.normal(0, noise, (4, 2)) for _ in range(3)]
    return g


def test_standardize_cells_zscores_features():
    cells = cs.aggregate_cells(_summary_df(), feature_names=["f0", "f1"])
    z = cs.standardize_cells(cells, feature_names=["f0", "f1"])
    assert np.allclose(z[["f0", "f1"]].mean().to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(z[["f0", "f1"]].std(ddof=0).to_numpy(), 1.0, atol=1e-9)


def test_U_nonneg_and_larger_when_separated():
    sep = _sep_groups()
    mixed = {o: [rng.normal(0, 1, (4, 2)) for _ in range(3)] for o in ("H", "S", "M")}
    assert cs.objective_separation_U(sep) >= 0.0
    assert cs.objective_separation_U(sep) > cs.objective_separation_U(mixed)


def test_permutation_significant_with_replicates():
    res = cs.objective_separation_permutation(_sep_groups(), n_perm=500, seed=1)
    assert res["degenerate"] is False
    assert 0.0 < res["p"] <= 1.0 and res["p"] < 0.05          # clear separation -> significant


def test_permutation_degenerate_with_one_trajectory_each():
    one_each = {o: np.full((4, 2), lv) for o, lv in [("H", 0.0), ("S", 5.0), ("M", 10.0)]}
    res = cs.objective_separation_permutation(one_each, n_perm=200, seed=0)
    assert res["degenerate"] is True and np.isnan(res["p"])    # all-pairs U invariant to relabelling


def test_displacement_and_direction_cosines():
    traj = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 6.0]])
    assert np.allclose(cs.mean_displacement(traj), [3.0, 6.0])
    disps = {"H": np.array([1.0, 0.0]), "S": np.array([1.0, 0.0]), "M": np.array([-1.0, 0.0])}
    labels, C = cs.direction_cosines(disps)
    i, j, k = labels.index("H"), labels.index("S"), labels.index("M")
    assert np.isclose(C[i, j], 1.0) and np.isclose(C[i, k], -1.0)


def test_step_velocity_and_early_concentration():
    assert cs.step_velocity(np.zeros((6, 3))).shape == (5,)
    assert np.isclose(cs.early_concentration(np.array([3.0, 0.0, 0.0])), 1.0)
    assert np.isclose(cs.early_concentration(np.ones(3)), 1.0 / 3.0)


def test_checkpoint_order_null_flags_front_loaded_burst():
    traj = np.concatenate([[0.0], np.cumsum([10.0] + [1.0] * 8)])[:, None]   # big early jump
    res = cs.checkpoint_order_null(traj, n_shuffles=500, seed=2)
    assert res["velocity"].shape == (9,)
    assert 0.0 < res["p"] <= 1.0
    assert res["obs_concentration"] > res["null_mean"]         # early burst beats shuffled orders


def test_concentration_pvalue_value_permutation():
    res = cs.concentration_pvalue(np.array([10.0] + [1.0] * 8), n_shuffles=500, seed=3)
    assert 0.0 < res["p"] <= 1.0 and res["obs_concentration"] > res["null_mean"]


def test_checkpoint_order_null_diagrams_front_loaded():
    # one early-only H1 loop change, then stable -> velocity burst at the front
    big = [np.array([[0.0, 1.0]]), np.array([[0.0, 5.0]])]
    small = [np.array([[0.0, 1.0]]), np.array([[0.0, 1.0]])]
    seq = [big] + [small] * 5
    res = cs.checkpoint_order_null_diagrams(seq, hom_deg=1, n_shuffles=200, seed=0)
    assert res["velocity"].shape == (5,)
    assert 0.0 < res["p"] <= 1.0 and res["p"] < 0.5
    assert res["obs_concentration"] > res["null_mean"]
