import numpy as np
import pytest
import torch

from quakes.damper import amplification, optimal_tuning
from quakes.data import make_windows, monthly_counts, time_split
from quakes.model import QuakeNet


def test_catalogue_covers_every_month():
    counts = monthly_counts()
    assert counts.shape == (600, 9)
    assert str(counts.sum(axis=1).idxmax()) == "2011-03"  # Tohoku earthquake


def test_windows_never_contain_the_target():
    series = np.arange(30.0).reshape(-1, 1)
    X, y, _ = make_windows(series, window=5)
    assert (X.max(axis=1) < y).all()


def test_split_keeps_time_order():
    when = np.arange(24, 100)
    train, val, test = time_split(when, 100)
    assert when[train].max() < when[val].min() <= when[val].max() < when[test].min()


def test_network_shapes_and_attention_weights():
    net = QuakeNet().eval()
    x = torch.randn(4, 24)
    assert net(x).shape == (4,)
    h, _ = net.sequence(net.features(x.unsqueeze(1)).transpose(1, 2))
    _, weights = net.attention(h)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4))


@pytest.mark.parametrize("mass_ratio", [0.01, 0.05, 0.10])
def test_damper_matches_den_hartog_formula(mass_ratio):
    peak = amplification(np.linspace(0.5, 1.5, 20001), mass_ratio).max()
    assert peak == pytest.approx(np.sqrt(1 + 2 / mass_ratio), rel=0.02)


def test_optimal_tuning_is_slightly_below_building_frequency():
    f, z = optimal_tuning(0.05)
    assert 0.9 < f < 1
    assert 0 < z < 0.2
