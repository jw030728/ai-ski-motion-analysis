import cv2
import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate
from src.geometry import Joint, angle, intervals, pose_angles
from src.video import analyze, decoded_video, suspicion_flags


class StubPose:
    def __init__(self):
        self.calls = []

    def estimate(self, frame, timestamp_ms):
        self.calls.append((frame.copy(), timestamp_ms))
        return {
            "left_hip": Joint(10, 10, 0.9), "left_knee": Joint(10, 20, 0.9),
            "left_ankle": Joint(20, 20, 0.9 if timestamp_ms != 200 else 0.2),
            "right_hip": Joint(-1, 20, 0.9),
        }


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for brightness in [0, 40, 80, 120, 160]:
        writer.write(np.full((48, 64, 3), brightness, dtype=np.uint8))
    writer.release()
    return path


def test_angles_and_missing():
    assert angle([1, 0], [0, 1]) == pytest.approx(90)
    assert angle([1, 0], [-1, 0]) == pytest.approx(180)
    assert np.isnan(angle([0, 0], [1, 0]))
    points = {f"{side}_{part}": Joint(x, y, 1.0)
              for side, x in (("left", 10), ("right", 20))
              for part, y in (("shoulder", 5), ("hip", 20), ("knee", 30))}
    measures = pose_angles(points)
    assert measures["left_hip"] == pytest.approx(180)
    assert measures["trunk_tilt"] == pytest.approx(0)
    assert np.isnan(measures["left_knee"])


def test_intervals_and_flags():
    assert intervals([]) == []
    assert intervals([True, False, True, True]) == [(0, 0), (2, 3)]
    table = pd.DataFrame({"left_knee_deg": [20, 21, np.nan, 20, 90, 100]})
    assert suspicion_flags(table, "left_knee", 60, 90, 2).tolist() == [
        True, True, False, False, False, False
    ]


def test_paired_frames_and_confidence(video):
    a, b = StubPose(), StubPose()
    tables = analyze(video, {"a": a, "b": b})
    for (fa, ta), (fb, tb) in zip(a.calls, b.calls, strict=True):
        assert ta == tb
        np.testing.assert_array_equal(fa, fb)
    assert [t for _, t in a.calls] == [0, 100, 200, 300, 400]
    frames = tables["a"]
    assert frames.left_knee_deg.dropna().tolist() == [90.0] * 4
    assert frames.left_ankle_detected.tolist() == [True, True, False, True, True]
    assert frames.left_ankle_score.iloc[2] == pytest.approx(0.2)
    assert np.isnan(frames.left_ankle_x.iloc[2])
    assert not frames.right_hip_detected.any()


def test_overlay_has_all_frames(video, tmp_path):
    path = tmp_path / "overlay.mp4"
    analyze(video, {"test": StubPose()}, overlay=path)
    with decoded_video(path) as (fps, frames):
        assert fps == pytest.approx(10)
        assert sum(1 for _ in frames) == 5


def test_evaluation_denominators(video):
    frames = analyze(video, {"test": StubPose()})["test"]
    labels = pd.DataFrame([
        (0, "left_ankle", 1, 17, 16),
        (2, "left_ankle", 1, 20, 20),
        (4, "left_ankle", 0, np.nan, np.nan),
    ], columns=["frame", "joint", "visible", "x", "y"])
    scores, speed = evaluate(frames, labels, warmup=1)
    ankle = scores.loc["left_ankle"]
    assert ankle.detection_rate == pytest.approx(0.8)
    assert ankle.visible_detection_rate == pytest.approx(0.5)
    assert ankle.mean_error_px == pytest.approx(5)
    assert ankle.occluded_detected == 1
    assert ankle.jitter_triplets == 0
    assert np.isnan(ankle.mean_jitter_px)
    assert scores.loc["left_knee", "mean_jitter_px"] == 0
    assert speed["timed_frames"] == 4
    assert np.isnan(evaluate(frames)[0].loc["all", "mean_error_px"])
    with pytest.raises(ValueError):
        evaluate(frames, pd.concat([labels, labels]))


def test_invalid_video(tmp_path):
    with pytest.raises(ValueError):
        analyze(tmp_path / "absent.mp4", {"test": StubPose()})


def test_yolo_masked_coordinates_are_missing():
    from types import SimpleNamespace

    import torch
    from ultralytics.engine.results import Keypoints

    from src.models import YoloPose

    raw = torch.full((1, 17, 3), 0.4)
    raw[..., :2] = 25
    raw[0, 6, 2] = 0.9
    keypoints = Keypoints(raw, (64, 48))
    result = SimpleNamespace(keypoints=keypoints, boxes=SimpleNamespace(conf=torch.tensor([0.9])))
    adapter = YoloPose.__new__(YoloPose)
    adapter.model = SimpleNamespace(predict=lambda *args, **kwargs: [result])
    points = adapter.estimate(np.zeros((48, 64, 3), dtype=np.uint8), 0)
    assert points["left_shoulder"].score == pytest.approx(0.4)
    assert not points["left_shoulder"].accepted(0.3, 64, 48)
    assert points["right_shoulder"].accepted(0.5, 64, 48)
