"""공통 관절의 가용성, 수동 라벨 대비 오차 및 시간 안정성."""
import numpy as np
import pandas as pd

from src.geometry import JOINTS


def validate_labels(labels, table):
    required = ["frame", "joint", "visible", "x", "y"]
    if not set(required).issubset(labels.columns):
        raise ValueError("라벨 CSV에 frame,joint,visible,x,y 열이 필요합니다.")
    labels = labels[required].copy()
    labels["frame"] = pd.to_numeric(labels["frame"], errors="raise")
    labels["visible"] = pd.to_numeric(labels["visible"], errors="raise")
    for axis in ("x", "y"):
        labels[axis] = pd.to_numeric(labels[axis], errors="raise")
    if (not labels["frame"].isin(table["frame"]).all()
            or not labels["joint"].isin(JOINTS).all()
            or not labels["visible"].isin([0, 1]).all()
            or labels.duplicated(["frame", "joint"]).any()):
        raise ValueError("프레임/관절/가시성 값 또는 중복 라벨을 확인하세요.")
    visible = labels[labels["visible"] == 1].merge(
        table[["frame", "width", "height"]], on="frame", validate="many_to_one"
    )
    if not ((0 <= visible.x) & (visible.x < visible.width)
            & (0 <= visible.y) & (visible.y < visible.height)).all():
        raise ValueError("가시 관절 좌표는 프레임 안의 유한한 픽셀 좌표여야 합니다.")
    return labels


def evaluate(table, labels=None, warmup=5):
    if labels is not None:
        labels = validate_labels(labels, table)
    per_joint = []
    for name in JOINTS:
        detected = table[f"{name}_detected"].to_numpy(dtype=bool)
        predicted = table[[f"{name}_x", f"{name}_y"]].to_numpy()
        # 연속 세 프레임의 2차 차분으로 등속 이동을 상쇄한다.
        jitter = np.linalg.norm(np.diff(predicted, n=2, axis=0), axis=1)
        jitter = jitter[np.isfinite(jitter)]
        measured = pd.DataFrame({"frame": table.frame, "detected": detected,
                                 "pred_x": predicted[:, 0], "pred_y": predicted[:, 1]})
        visible_count = visible_detected = occluded_count = occluded_detected = 0
        error_sum = 0.0
        if labels is not None:
            matched = labels[labels["joint"] == name].merge(measured, on="frame")
            visible = matched["visible"] == 1
            visible_count = int(visible.sum())
            visible_detected = int((visible & matched.detected).sum())
            occluded_count = int((~visible).sum())
            occluded_detected = int((~visible & matched.detected).sum())
            pairs = matched[visible & matched.detected]
            error_sum = float(np.hypot(pairs.x - pairs.pred_x, pairs.y - pairs.pred_y).sum())

        per_joint.append({
            "joint": name, "frame_count": len(table), "detected_count": int(detected.sum()),
            "visible_count": visible_count, "visible_detected": visible_detected,
            "occluded_count": occluded_count, "occluded_detected": occluded_detected,
            "error_px_sum": error_sum, "jitter_triplets": len(jitter),
            "jitter_px_sum": float(jitter.sum()),
        })

    scores = pd.DataFrame(per_joint).set_index("joint")
    scores.loc["all"] = scores.sum()
    for metric, numerator, denominator in (
        ("detection_rate", "detected_count", "frame_count"),
        ("visible_detection_rate", "visible_detected", "visible_count"),
        ("mean_error_px", "error_px_sum", "visible_detected"),
        ("mean_jitter_px", "jitter_px_sum", "jitter_triplets"),
    ):
        scores[metric] = scores[numerator] / scores[denominator].replace(0, np.nan)
    times = table["inference_ms"].iloc[warmup:]
    seconds = times.sum() / 1000
    speed = {
        "warmup_frames_excluded": min(warmup, len(table)),
        "timed_frames": len(times),
        "adapter_fps": float(len(times) / seconds) if seconds > 0 else None,
        "median_ms": float(times.median()) if len(times) else None,
        "p95_ms": float(times.quantile(0.95)) if len(times) else None,
    }
    return scores, speed
