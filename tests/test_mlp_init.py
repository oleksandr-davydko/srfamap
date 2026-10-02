"""StatisticalRadiomicMLP initialisation: He (Kaiming) normal weights, zero biases, and
reproducible from torch's global seed -- the property the pipeline relies on to give
the base model and every ROAR/KAR retrain of a split the same starting weights."""
import math

import torch

from nn.pytorch.radiomics.radiomic_mlp import StatisticalRadiomicMLP


def _linears(model):
    return [m for m in model.classification_model if isinstance(m, torch.nn.Linear)]


def _build(seed, **kwargs):
    torch.manual_seed(seed)
    return StatisticalRadiomicMLP('cpu', in_features=kwargs.pop('in_features', 512), **kwargs)


def test_same_seed_gives_identical_weights():
    a, b = _build(3), _build(3)
    for x, y in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.equal(x, y)


def test_different_seeds_give_different_weights():
    a, b = _build(3), _build(4)
    assert not torch.equal(_linears(a)[0].weight, _linears(b)[0].weight)


def test_kaiming_scale_and_zero_bias():
    model = _build(0, in_features=2048, hidden_size=1024, hidden_layers=4)
    linears = _linears(model)
    for i, layer in enumerate(linears):
        fan_in = layer.weight.shape[1]
        gain = math.sqrt(2.0) if i < len(linears) - 1 else 1.0   # ReLU blocks vs head
        expected = gain / math.sqrt(fan_in)
        assert abs(layer.weight.std().item() - expected) / expected < 0.05, (i, layer.weight.std())
        assert abs(layer.weight.mean().item()) < 0.1 * expected
        assert torch.count_nonzero(layer.bias) == 0


def test_depth_parameter_keeps_layout():
    model = _build(0, hidden_layers=8)
    assert len(_linears(model)) == 9
