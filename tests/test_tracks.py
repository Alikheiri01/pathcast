import numpy as np

from pathcast.tracks import Detection, TrackHistory, observed_window


def test_foot_point_is_bottom_centre():
    assert Detection(1, 10, 20, 30, 80).foot_point == (20, 80)


def test_history_keeps_tracks_apart():
    history = TrackHistory()
    history.add(0, Detection(1, 0, 0, 2, 4))
    history.add(0, Detection(2, 10, 0, 12, 4))
    assert history.points(1) == {0: (1, 4)}
    assert history.points(99) == {}


def test_window_takes_every_step_th_frame():
    points = {f: (float(f), 0.0) for f in range(0, 31)}
    window = observed_window(points, current_frame=20, step=10, length=3)
    np.testing.assert_array_equal(window, [[0, 0], [10, 0], [20, 0]])


def test_window_is_none_when_history_has_a_gap():
    points = {0: (0.0, 0.0), 20: (2.0, 0.0)}
    assert observed_window(points, current_frame=20, step=10, length=3) is None
