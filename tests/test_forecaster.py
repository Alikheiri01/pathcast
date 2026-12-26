import torch

from pathcast.data import load_windows
from pathcast.forecaster import Forecaster, constant_velocity, displacement_errors


def straight_line(length):
    return torch.stack([torch.arange(length) * 0.4, torch.zeros(length)], dim=1)[None]


def test_baseline_is_exact_on_a_straight_line():
    path = straight_line(20)
    ade, fde = displacement_errors(constant_velocity(path[:, :8]), path[:, 8:])
    assert ade < 1e-5 and fde < 1e-5


def test_untrained_model_equals_the_baseline():
    observed = torch.randn(3, 8, 2)
    model = Forecaster().eval()
    torch.testing.assert_close(model(observed), constant_velocity(observed))


def test_windows_skip_tracks_with_gaps(tmp_path):
    rows = [f"{10 * i}\t1\t{i}\t0" for i in range(21)]  # 21 steps: two windows
    rows += [f"{10 * i}\t2\t{i}\t0" for i in range(30) if i != 15]  # gap: none
    (tmp_path / "scene.txt").write_text("\n".join(rows))
    assert load_windows(tmp_path).shape == (2, 20, 2)
