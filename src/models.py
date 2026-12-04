"""두 모델의 공통 관절을 디코딩된 원본의 픽셀 좌표로 반환한다."""
import os
from pathlib import Path

import cv2

from src.geometry import JOINTS, Joint

MP_IDS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
YOLO_IDS = tuple(range(5, 17))
ASSETS = {
    "mediapipe": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    ),
    "yolo": (
        "yolo11n-pose.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt",
    ),
}


class MediaPipePose:
    def __init__(self, weights):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.model = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(weights)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
        )

    def estimate(self, frame, timestamp_ms):
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        poses = self.model.detect_for_video(image, timestamp_ms).pose_landmarks
        if not poses:
            return {}
        return {
            name: Joint(poses[0][index].x * width, poses[0][index].y * height,
                        poses[0][index].visibility or 0.0)
            for name, index in zip(JOINTS, MP_IDS)
        }

    def close(self):
        self.model.close()


class YoloPose:
    def __init__(self, weights):
        os.environ.setdefault("YOLO_OFFLINE", "True")
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="pose")

    def estimate(self, frame, timestamp_ms):
        result = self.model.predict(frame, device="cpu", imgsz=640, conf=0.25,
                                    verbose=False)[0]
        if result.keypoints is None or not len(result.keypoints):
            return {}
        person = int(result.boxes.conf.argmax().item())
        points = result.keypoints.data[person].cpu().numpy()
        joints = {}
        for name, index in zip(JOINTS, YOLO_IDS):
            x, y, score = map(float, points[index])
            # 이 Ultralytics 버전은 confidence 0.5 미만인 좌표를 이미 (0, 0)으로 덮어쓴다.
            if score < 0.5:
                x = y = float("nan")
            joints[name] = Joint(x, y, score)
        return joints

    def close(self):
        pass


def build_model(name, directory="models"):
    filename, _ = ASSETS[name]
    weights = Path(directory) / filename
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} 필요. python -m src.download_models 실행")
    return {"mediapipe": MediaPipePose, "yolo": YoloPose}[name](weights)
