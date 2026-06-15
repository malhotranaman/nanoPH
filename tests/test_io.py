import numpy as np

from phlatent.extract.io import hash_prompts, load_activations, save_activations


def test_roundtrip(tmp_path):
    arrays = {1: np.random.randn(20, 8).astype(np.float32), 8: np.random.randn(20, 8)}
    meta = {"model": "pythia-160m", "metric": "euclidean", "seed": 0}
    path = save_activations(tmp_path / "acts", arrays, meta)
    assert path.suffix == ".npz" and path.exists()
    assert path.with_suffix(".json").exists()

    loaded, loaded_meta = load_activations(tmp_path / "acts")
    assert set(loaded) == {1, 8}
    assert np.allclose(loaded[1], arrays[1])
    assert loaded[1].dtype == np.float32  # stored as float32
    assert loaded_meta["model"] == "pythia-160m"
    assert loaded_meta["layers"] == [1, 8]
    assert loaded_meta["shapes"]["1"] == [20, 8]


def test_hash_is_stable_and_sensitive():
    a = hash_prompts(["hello", "world"])
    assert a == hash_prompts(["hello", "world"])
    assert a != hash_prompts(["hello", "world!"])
