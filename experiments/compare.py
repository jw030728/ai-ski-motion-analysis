"""동일 입력 클립에서 두 모델의 관절 좌표 및 실험 지표를 저장한다."""
import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import pandas as pd

from src.evaluation import evaluate
from src.models import ASSETS, build_model
from src.video import analyze


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--condition", type=Path, help="조건을 기록한 JSON")
    parser.add_argument("--weights", type=Path, default=Path("models"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--reverse-order", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.warmup < 0 or not 0 <= args.threshold <= 1:
        parser.error("출력은 아직 없는 경로여야 하며 워밍업과 임계값이 유효해야 합니다.")

    labels = pd.read_csv(args.labels) if args.labels else None
    condition = json.loads(args.condition.read_text(encoding="utf-8")) if args.condition else {}
    order = list(ASSETS)
    if args.reverse_order:
        order.reverse()
    metadata = {
        "source_sha256": sha256(args.video),
        "labels_sha256": sha256(args.labels) if args.labels else None,
        "weights_sha256": {name: sha256(args.weights / ASSETS[name][0]) for name in order},
        "condition": condition,
        "threshold": args.threshold,
        "device": "cpu",
        "order": order,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": sys.version,
        "packages": {name: version(name) for name in
                     ("mediapipe", "ultralytics", "torch", "torchvision", "opencv-python",
                      "opencv-contrib-python", "numpy", "pandas")},
    }
    with ExitStack() as cleanup:
        models = {}
        for name in order:
            models[name] = build_model(name, args.weights)
            cleanup.callback(models[name].close)
        tables = analyze(args.video, models, threshold=args.threshold)
    reports = {name: evaluate(table, labels, args.warmup) for name, table in tables.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        scores, speed = reports[name]
        table.to_csv(args.out / f"{name}_frames.csv", index=False)
        scores.to_csv(args.out / f"{name}_metrics.csv")
        metadata.setdefault("speed", {})[name] = speed
    (args.out / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
