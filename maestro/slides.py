"""Presentation deck: images (and PDFs, if PyMuPDF is installed) from the slides/ folder.

If the folder is empty, a short demo deck about Maestro itself is generated.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class SlideDeck:
    def __init__(self, folder: Path, size: tuple[int, int]):
        self.folder = Path(folder)
        self.size = size  # screen (h, w)
        self._pages: list[tuple[Path, int | None]] = []
        self._cache: dict[int, np.ndarray] = {}
        self.loaded = False

    def load(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        if not any(p.suffix.lower() in IMAGE_EXTS | {".pdf"} for p in self.folder.iterdir()):
            make_demo_deck(self.folder)
        pages: list[tuple[Path, int | None]] = []
        for p in sorted(self.folder.iterdir()):
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                pages.append((p, None))
            elif ext == ".pdf":
                try:
                    import fitz  # PyMuPDF (optional)
                    with fitz.open(p) as doc:
                        pages.extend((p, i) for i in range(doc.page_count))
                except ImportError:
                    print(f"Skipping {p.name}: install PyMuPDF (pip install pymupdf) for PDF slides")
        self._pages = pages
        self._cache.clear()
        self.loaded = True

    def __len__(self) -> int:
        return len(self._pages)

    def _source(self, i: int) -> np.ndarray | None:
        path, page = self._pages[i]
        if page is None:
            data = np.fromfile(str(path), np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        import fitz
        with fitz.open(path) as doc:
            pg = doc[page]
            zoom = 1600 / max(pg.rect.width, 1)
            pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if pix.n == 3 else img[..., :3].copy()

    def card_rect(self, i: int) -> tuple[int, int, int, int]:
        """Where slide i sits on screen (at the default view): fitted and centred."""
        h, w = self.size
        img = self.image_source_shape(i)
        max_w, max_h = w - 2 * 110, h - 2 * 96
        s = min(max_w / img[1], max_h / img[0])
        cw, ch = int(img[1] * s), int(img[0] * s)
        return (w - cw) // 2, (h - ch) // 2 + 8, cw, ch

    def image_source_shape(self, i: int) -> tuple[int, int]:
        return self._raw(i).shape[:2]

    def _raw(self, i: int) -> np.ndarray:
        key = -1 - i
        if key not in self._cache:
            img = self._source(i)
            if img is None:
                img = np.full((900, 1600, 3), 40, np.uint8)
            self._cache[key] = img
        return self._cache[key]

    def image(self, i: int) -> np.ndarray:
        """Slide i resized to its card size."""
        if i not in self._cache:
            _, _, cw, ch = self.card_rect(i)
            self._cache[i] = cv2.resize(self._raw(i), (cw, ch), interpolation=cv2.INTER_AREA)
        return self._cache[i]


# ---------------------------------------------------------------- demo deck
def _font(size: int, bold: bool = False):
    from .ui import TextRenderer
    weight = "semibold" if bold else "regular"
    return TextRenderer()._font(weight, size)


def _serif(size: int):
    from .ui import TextRenderer
    return TextRenderer()._font("serif", size)


def make_demo_deck(folder: Path) -> None:
    W, H = 1600, 900
    ink = (24, 28, 44)
    dim = (98, 104, 122)
    gold = (196, 150, 52)
    paper = (250, 249, 245)

    def base(title: str | None = None, number: int | None = None):
        img = Image.new("RGB", (W, H), paper)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, 10], fill=gold)
        if title:
            d.text((110, 92), title, font=_serif(64), fill=ink)
            d.line([(112, 186), (232, 186)], fill=gold, width=4)
        if number:
            d.text((W - 110, H - 70), f"{number:02d}", font=_font(26), fill=dim, anchor="ra")
        d.text((110, H - 70), "MAESTRO", font=_font(22, True), fill=dim)
        return img, d

    slides = []
    img, d = base()
    d.text((W // 2, 330), "M A E S T R O", font=_serif(120), fill=ink, anchor="mm")
    d.line([(W // 2 - 140, 420), (W // 2 + 140, 420)], fill=gold, width=4)
    d.text((W // 2, 490), "Conduct your canvas", font=_serif(48), fill=dim, anchor="mm")
    d.text((W // 2, 640), "A gesture-driven creative studio built on computer vision",
           font=_font(32), fill=ink, anchor="mm")
    slides.append(img)

    img, d = base("How it works", 2)
    steps = ["Camera", "Hand landmarks", "Gestures", "Vector canvas", "Renderer"]
    notes = ["30 fps", "MediaPipe · 21 pts", "angles · filters", "undo · zoom · SVG", "glass UI · glow"]
    bw, gap, y = 230, 50, 400
    x = (W - (len(steps) * bw + (len(steps) - 1) * gap)) // 2
    for i, (s, n) in enumerate(zip(steps, notes)):
        d.rounded_rectangle([x, y, x + bw, y + 150], radius=22, outline=ink, width=3)
        d.text((x + bw // 2, y + 58), s, font=_font(30, True), fill=ink, anchor="mm")
        d.text((x + bw // 2, y + 104), n, font=_font(22), fill=dim, anchor="mm")
        if i < len(steps) - 1:
            ax = x + bw + 8
            d.line([(ax, y + 75), (ax + gap - 16, y + 75)], fill=gold, width=4)
            d.polygon([(ax + gap - 16, y + 65), (ax + gap - 4, y + 75), (ax + gap - 16, y + 85)], fill=gold)
        x += bw + gap
    slides.append(img)

    img, d = base("Computer vision inside", 3)
    bullets = [
        ("Hand tracking", "21 landmarks per hand, two hands, in real time"),
        ("Gesture recognition", "rotation-invariant joint angles, hysteresis, One-Euro smoothing"),
        ("Shape perfection", "contour analysis: polygon approximation, fill ratio, circularity"),
        ("Symbol recognition", "$P point-cloud matching for stars, hearts, arrows ..."),
        ("Air writing", "our own CNN trained on 131,600 EMNIST characters"),
        ("Presenter mode", "selfie segmentation puts you inside the canvas"),
    ]
    for i, (a, b) in enumerate(bullets):
        yy = 250 + i * 92
        d.ellipse([116, yy + 14, 132, yy + 30], fill=gold)
        d.text((160, yy), a, font=_font(34, True), fill=ink)
        d.text((560, yy + 4), b, font=_font(30), fill=dim)
    slides.append(img)

    img, d = base("Try it", 4)
    tips = [("Swipe", "open hand, quick sideways move  ->  next / previous slide"),
            ("Laser", "two fingers  ->  laser pointer"),
            ("Annotate", "index finger draws on this slide; each slide keeps its own ink"),
            ("Menu", "hold an open palm for the radial menu")]
    for i, (a, b) in enumerate(tips):
        yy = 290 + i * 110
        d.text((160, yy), a, font=_serif(44), fill=gold)
        d.text((460, yy + 10), b, font=_font(32), fill=ink)
    slides.append(img)

    folder.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(slides, 1):
        s.save(folder / f"demo_{i:02d}.png")
