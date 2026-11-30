"""Launch Maestro.

    python main.py                 # default webcam, 1280x720
    python main.py --camera 1      # another camera
    python main.py --dominant left # left-handed drawing
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from maestro.config import HAND_MODEL_PATH, HAND_MODEL_URL, SEGMENTER_MODEL_URL, Settings


def ensure_model(path: Path, url: str, required: bool = True) -> None:
    if path.exists():
        return
    print(f"Downloading {path.name} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as exc:  # noqa: BLE001 - show a friendly message for any network failure
        tmp.unlink(missing_ok=True)
        msg = (f"Could not download {path.name} ({exc}).\n"
               f"Download it manually from:\n  {url}\nand save it as:\n  {path}")
        if required:
            sys.exit(msg)
        print(msg + "\n(Presenter scene will be unavailable.)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Maestro - conduct your canvas")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--dominant", choices=["right", "left"], default="right",
                    help="hand used for drawing")
    ap.add_argument("--no-pip", action="store_true", help="hide the camera preview in Studio scene")
    ap.add_argument("--model", type=Path, default=HAND_MODEL_PATH, help="path to hand_landmarker.task")
    args = ap.parse_args()

    settings = Settings(camera=args.camera, width=args.width, height=args.height,
                        dominant_hand=args.dominant.capitalize(), show_pip=not args.no_pip,
                        model_path=args.model)
    ensure_model(settings.model_path, HAND_MODEL_URL)
    ensure_model(settings.segmenter_path, SEGMENTER_MODEL_URL, required=False)

    from maestro.app import MaestroApp  # imported late so --help stays fast

    MaestroApp(settings).run()


if __name__ == "__main__":
    main()
