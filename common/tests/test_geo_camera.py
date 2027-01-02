"""カメラの道筋の補間。"""

import pytest

from common.geo.camera import camera_frames

A = {"t": 0, "lon": 139.0, "lat": 35.0, "range": 8000, "heading": 350, "pitch": -40}
B = {"t": 2, "lon": 139.1, "lat": 35.2, "range": 2000, "heading": 10, "pitch": -20, "alt": 50}


def test_frames_start_and_end_on_the_keys():
    f = camera_frames([A, B], fps=30)
    assert len(f) == 61 and [f[0]["index"], f[-1]["index"]] == [0, 60]
    assert f[0]["lon"] == 139.0 and f[0]["range"] == pytest.approx(8000) and f[0]["alt"] == 0.0
    assert f[-1]["lat"] == pytest.approx(35.2) and f[-1]["range"] == pytest.approx(2000) and f[-1]["alt"] == pytest.approx(50)
    assert f[-1]["t"] == 2.0


def test_heading_turns_the_short_way_and_range_is_geometric():
    f = camera_frames([A, B], fps=30, ease=False)
    mid = f[30]
    assert mid["heading"] == pytest.approx(0.0, abs=1e-6) or mid["heading"] == pytest.approx(360.0, abs=1e-6)
    assert mid["range"] == pytest.approx(4000)                       # 8000 と 2000 の、掛け算での真ん中
    assert all(not (20 < x["heading"] < 340) for x in f)             # 遠回りしない


def test_ease_slows_both_ends_and_keeps_the_middle():
    plain, eased = camera_frames([A, B], fps=30, ease=False), camera_frames([A, B], fps=30)
    assert eased[1]["lon"] - eased[0]["lon"] < 0.1 * (plain[1]["lon"] - plain[0]["lon"])
    assert eased[30]["lon"] == pytest.approx(plain[30]["lon"])
    assert eased == camera_frames([A, B], fps=30)                    # 同じ入力から同じ結果


def test_middle_keys_are_passed_without_overshoot():
    keys = [A, {**A, "t": 1, "lon": 139.05, "pitch": -40}, {**A, "t": 2, "lon": 139.05, "pitch": -40}]
    f = camera_frames(keys, fps=10, ease=False)
    assert f[10]["lon"] == pytest.approx(139.05)
    assert max(x["lon"] for x in f) <= 139.05 + 1e-9


def test_bad_keys_are_rejected():
    with pytest.raises(ValueError):
        camera_frames([A], fps=30)
    with pytest.raises(ValueError):
        camera_frames([B, A], fps=30)
    with pytest.raises(ValueError):
        camera_frames([A, {"t": 1, "lon": 139.0, "lat": 35.0}], fps=30)
