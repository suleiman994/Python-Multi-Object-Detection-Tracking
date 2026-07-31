"""Run Computer Vision Series Phase 6."""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(root / "experiments" / "multi_object_detection_tracking.py")],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
