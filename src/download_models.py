"""공식 배포 주소에서 로컬 가중치를 준비한다."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

from src.models import ASSETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for filename, url in ASSETS.values():
        target = args.directory / filename
        if target.exists():
            print(f"이미 있음 {target}")
            continue
        with NamedTemporaryFile(dir=args.directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                with urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, stream)
                stream.close()
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"저장 {target}")


if __name__ == "__main__":
    main()
