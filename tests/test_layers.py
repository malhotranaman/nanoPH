import pytest

from phlatent.extract.layers import evenly_spaced_layers


def test_five_layers_for_mistral():
    layers = evenly_spaced_layers(32, k=5)
    assert len(layers) <= 5
    assert layers == sorted(layers)
    assert min(layers) >= 1 and max(layers) == 32  # excludes embedding, includes last block


def test_include_embedding():
    assert 0 in evenly_spaced_layers(32, k=5, include_embedding=True)


def test_single_layer_is_last():
    assert evenly_spaced_layers(12, k=1) == [12]


def test_small_model():
    layers = evenly_spaced_layers(12, k=5)  # pythia-160m has 12 layers
    assert all(1 <= x <= 12 for x in layers)


def test_invalid_k():
    with pytest.raises(ValueError):
        evenly_spaced_layers(32, k=0)
