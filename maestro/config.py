"""Central configuration for Maestro: theme, palette, tools, paths and runtime settings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
EXPORT_DIR = ROOT / "exports"
SLIDES_DIR = ROOT / "slides"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
SEGMENTER_MODEL_PATH = MODELS_DIR / "selfie_segmenter.tflite"
SEGMENTER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)


def rgb(r: int, g: int, b: int) -> tuple[int, int, int]:
    """OpenCV works in BGR; colours are written as RGB here for readability."""
    return (b, g, r)


class Theme:
    BG_TOP = rgb(9, 11, 19)
    BG_BOTTOM = rgb(22, 26, 42)
    GRID = rgb(44, 50, 70)
    GRID_MAJOR = rgb(72, 80, 108)
    ACCENT = rgb(240, 196, 90)
    TEXT = rgb(236, 238, 244)
    TEXT_DIM = rgb(146, 152, 170)
    GLASS = rgb(16, 18, 28)
    GUIDE = rgb(120, 100, 56)
    SKELETON = rgb(210, 214, 228)
    LIVE = rgb(239, 68, 68)


PALETTE: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Pearl", rgb(245, 245, 250)),
    ("Gold", rgb(240, 196, 90)),
    ("Rose", rgb(244, 114, 152)),
    ("Violet", rgb(167, 139, 250)),
    ("Sky", rgb(96, 184, 250)),
    ("Mint", rgb(94, 234, 180)),
    ("Lime", rgb(190, 242, 100)),
    ("Crimson", rgb(239, 68, 68)),
)

BRUSHES = ("ink", "neon", "calligraphy", "rainbow", "eraser", "write")
BRUSH_LABELS = {
    "ink": "Ink",
    "neon": "Neon",
    "calligraphy": "Calligraphy",
    "rainbow": "Prism",
    "eraser": "Eraser",
    "write": "Air Write",
}
SCENES = ("Studio", "Camera", "Presenter", "Slides")

# (label, base width in px)
SIZES = (("Fine", 3), ("Medium", 6), ("Bold", 11), ("Heavy", 18))

# (label, rotational copies, mirrored)
SYMMETRY = (
    ("Off", 1, False),
    ("Mirror", 1, True),
    ("Radial 6", 6, False),
    ("Kaleido 8", 8, True),
)


@dataclass
class Settings:
    camera: int = 0
    width: int = 1280
    height: int = 720
    detect_width: int = 640
    dominant_hand: str = "Right"
    show_pip: bool = True
    model_path: Path = HAND_MODEL_PATH
    segmenter_path: Path = SEGMENTER_MODEL_PATH
    slides_dir: Path = SLIDES_DIR
    export_dir: Path = EXPORT_DIR
