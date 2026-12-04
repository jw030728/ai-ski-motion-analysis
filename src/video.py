"""디코딩, 프레임별 기록, 스켈레톤 영상 및 의심 구간 생성."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

from src.geometry import ANGLE_NAMES, EDGES, JOINTS, intervals, pose_angles


@contextmanager
def decoded_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError("영상을 열 수 없거나 FPS 메타데이터가 유효하지 않습니다.")

        def frames():
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                yield frame

        yield fps, frames()
    finally:
        capture.release()


def draw_pose(frame, points):
    output = frame.copy()
    pixels = {name: (int(joint.x), int(joint.y)) for name, joint in points.items()}
    for a, b in EDGES:
        if JOINTS[a] in pixels and JOINTS[b] in pixels:
            cv2.line(output, pixels[JOINTS[a]], pixels[JOINTS[b]], (40, 240, 220), 2)
    for pixel in pixels.values():
        cv2.circle(output, pixel, 4, (80, 200, 255), -1)
    return output


def analyze(path, models, threshold=0.5, overlay=None, progress=None):
    """동일한 디코딩 프레임을 각 모델에 전달한다."""
    if overlay is not None and len(models) != 1:
        raise ValueError("오버레이 생성에는 모델 한 개가 필요합니다.")
    if not models or not 0 <= threshold <= 1:
        raise ValueError("최소 한 모델과 0~1 사이 임계값이 필요합니다.")

    rows = {name: [] for name in models}
    with decoded_video(path) as (fps, frames), ExitStack() as stack:
        writer = None
        timestamp_ms = -1
        for index, frame in enumerate(frames):
            height, width = frame.shape[:2]
            time_s = index / fps
            timestamp_ms = max(timestamp_ms + 1, round(time_s * 1000))
            for name, model in models.items():
                start = perf_counter()
                predicted = model.estimate(frame, timestamp_ms)
                inference_ms = (perf_counter() - start) * 1000
                accepted = {
                    joint: point for joint, point in predicted.items()
                    if point.accepted(threshold, width, height)
                }
                row = dict(frame=index, time_s=time_s, width=width, height=height,
                           inference_ms=inference_ms, detected_joints=len(accepted))
                for joint in JOINTS:
                    raw = predicted.get(joint)
                    valid = accepted.get(joint)
                    row.update({
                        f"{joint}_x": valid.x if valid else np.nan,
                        f"{joint}_y": valid.y if valid else np.nan,
                        f"{joint}_score": raw.score if raw else np.nan,
                        f"{joint}_detected": valid is not None,
                    })
                row.update({f"{key}_deg": value for key, value in pose_angles(accepted).items()})
                rows[name].append(row)
                if overlay is not None:
                    if writer is None:
                        writer = imageio_ffmpeg.write_frames(
                            str(Path(overlay)), (width, height), fps=fps, codec="libx264",
                            pix_fmt_in="bgr24", macro_block_size=1,
                            output_params=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"],
                        )
                        stack.callback(writer.close)
                        writer.send(None)
                    writer.send(np.ascontiguousarray(draw_pose(frame, accepted)))
            if progress:
                progress(index + 1)
        if not any(rows.values()):
            raise ValueError("디코딩 가능한 프레임이 없습니다.")
    if overlay is not None:
        with decoded_video(overlay) as (_, output_frames):
            if next(output_frames, None) is None:
                raise ValueError("오버레이 영상 인코딩에 실패했습니다.")
    return {name: pd.DataFrame(records) for name, records in rows.items()}


def suspicion_flags(table, angle_name, lower, upper, minimum_frames):
    """사용자가 설정한 영상 평면 각도 범위를 연속으로 벗어나는 프레임."""
    if angle_name not in ANGLE_NAMES or not 0 <= lower <= upper <= 180 or minimum_frames < 1:
        raise ValueError("각도 범위 또는 최소 연속 프레임 수가 유효하지 않습니다.")
    values = table[f"{angle_name}_deg"]
    mask = np.zeros(len(values), dtype=bool)
    for start, end in intervals((values < lower) | (values > upper)):
        if end - start + 1 >= minimum_frames:
            mask[start:end + 1] = True
    return mask
