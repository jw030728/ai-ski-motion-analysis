"""영상 픽셀 좌표에서 관절과 각도를 계산한다."""
from dataclasses import dataclass

import numpy as np

JOINTS = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
EDGES = (
    (0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7),
    (6, 7), (6, 8), (8, 10), (7, 9), (9, 11),
)
ANGLE_NAMES = ("left_knee", "right_knee", "left_hip", "right_hip", "trunk_tilt")


@dataclass(frozen=True)
class Joint:
    x: float
    y: float
    score: float

    def accepted(self, threshold, width, height):
        return (
            self.score >= threshold and self.score > 0
            and 0 <= self.x < width and 0 <= self.y < height
        )


def angle(u, v):
    """내적을 이용해 두 벡터 사이의 작은 각을 도 단위로 반환한다."""
    scale = np.linalg.norm(u) * np.linalg.norm(v)
    if scale <= 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / scale, -1, 1))))


def pose_angles(points):
    def at(index):
        joint = points.get(JOINTS[index])
        return np.array([joint.x, joint.y]) if joint else np.full(2, np.nan)

    def interior(a, b, c):
        return angle(at(a) - at(b), at(c) - at(b))

    torso = (at(0) + at(1) - at(6) - at(7)) / 2
    return dict(zip(ANGLE_NAMES, (
        interior(6, 8, 10), interior(7, 9, 11),
        interior(0, 6, 8), interior(1, 7, 9),
        angle(torso, np.array([0, -1])),
    )))


def intervals(mask):
    """참인 연속 구간을 양 끝 프레임을 포함하는 튜플로 반환한다."""
    padded = np.r_[False, np.asarray(mask, dtype=bool), False]
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(start), int(stop - 1)) for start, stop in changes.reshape(-1, 2)]
