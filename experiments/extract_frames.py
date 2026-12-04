"""동일 프레임 번호의 PNG 파일과 빈 수동 라벨 양식을 만든다."""
import argparse
import csv
from pathlib import Path

import cv2

from src.geometry import JOINTS
from src.video import decoded_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=10)
    args = parser.parse_args()
    if args.every < 1 or args.out.exists():
        parser.error("--every는 양수이고 --out은 새 경로여야 합니다.")
    with decoded_video(args.video) as (_, frames):
        args.out.mkdir(parents=True)
        with (args.out / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
            labels = csv.writer(stream)
            labels.writerow(["frame", "joint", "visible", "x", "y"])
            for idx, frame in enumerate(frames):
                if idx % args.every:
                    continue
                if not cv2.imwrite(str(args.out / f"{idx:06d}.png"), frame):
                    raise OSError(f"프레임 {idx} 저장 실패")
                labels.writerows((idx, joint, "", "", "") for joint in JOINTS)


if __name__ == "__main__":
    main()
