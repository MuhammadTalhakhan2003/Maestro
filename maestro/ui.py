"""UI toolkit: crisp TrueType text, frosted-glass panels, pills, arcs and toasts."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Theme

_FONT_DIRS = [
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
    Path("/usr/share/fonts/truetype/dejavu"),
]
_FONT_FILES = {
    "regular": ["segoeui.ttf", "SFNS.ttf", "Helvetica.ttc", "arial.ttf", "DejaVuSans.ttf"],
    "semibold": ["seguisb.ttf", "SFNS.ttf", "Helvetica.ttc", "arialbd.ttf", "DejaVuSans-Bold.ttf"],
    "light": ["segoeuil.ttf", "SFNS.ttf", "Helvetica.ttc", "arial.ttf", "DejaVuSans.ttf"],
    "serif": ["pala.ttf", "georgia.ttf", "Palatino.ttc", "Georgia.ttf", "DejaVuSerif.ttf"],
}
SERIF_FAMILY = "Palatino Linotype, Palatino, Georgia, serif"


def ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


class TextRenderer:
    """Renders text with PIL (anti-aliased TrueType) and caches each string as a mask."""

    def __init__(self) -> None:
        self._fonts: dict = {}
        self._cache: dict = {}

    def _font(self, weight: str, size: int):
        key = (weight, size)
        if key not in self._fonts:
            font = None
            for name in _FONT_FILES.get(weight, _FONT_FILES["regular"]):
                for d in _FONT_DIRS:
                    p = d / name
                    if p.exists():
                        try:
                            font = ImageFont.truetype(str(p), size)
                            break
                        except OSError:
                            continue
                if font is not None:
                    break
            if font is None:
                font = ImageFont.load_default(size=size)
            self._fonts[key] = font
        return self._fonts[key]

    def sprite(self, text: str, size: int, weight: str = "regular", tracking: float = 0.0) -> np.ndarray:
        key = (text, size, weight, tracking)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        font = self._font(weight, size)
        ascent, descent = font.getmetrics()
        if tracking:
            width = sum(font.getlength(ch) for ch in text) + tracking * max(len(text) - 1, 0)
        else:
            width = font.getlength(text)
        img = Image.new("L", (int(np.ceil(width)) + 4, ascent + descent + 4), 0)
        draw = ImageDraw.Draw(img)
        if tracking:
            x = 2.0
            for ch in text:
                draw.text((x, 2), ch, font=font, fill=255)
                x += font.getlength(ch) + tracking
        else:
            draw.text((2, 2), text, font=font, fill=255)
        arr = np.array(img, dtype=np.uint8)
        if len(self._cache) > 1500:
            self._cache.clear()
        self._cache[key] = arr
        return arr

    def measure(self, text: str, size: int, weight: str = "regular", tracking: float = 0.0) -> tuple[int, int]:
        m = self.sprite(text, size, weight, tracking)
        return m.shape[1], m.shape[0]

    def draw(self, img: np.ndarray, text: str, org, size: int, color=Theme.TEXT,
             weight: str = "regular", anchor: str = "lt", alpha: float = 1.0,
             tracking: float = 0.0) -> tuple[int, int, int, int]:
        """anchor: two letters, horizontal (l/c/r) + vertical (t/m/b)."""
        if not text or alpha <= 0.01:
            return 0, 0, 0, 0
        m = self.sprite(text, size, weight, tracking)
        h, w = m.shape
        x, y = int(round(org[0])), int(round(org[1]))
        if anchor[0] == "c":
            x -= w // 2
        elif anchor[0] == "r":
            x -= w
        if anchor[1] == "m":
            y -= h // 2
        elif anchor[1] == "b":
            y -= h
        blend_mask(img, m, x, y, color, alpha)
        return x, y, w, h


def blend_mask(img: np.ndarray, mask: np.ndarray, x: int, y: int, color, alpha: float = 1.0) -> None:
    H, W = img.shape[:2]
    h, w = mask.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) * (alpha / 255.0)
    if m.ndim == 2:
        m = m[..., None]
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1.0 - m) + np.array(color, np.float32) * m).astype(np.uint8)


_rr_cache: dict = {}


def rounded_rect_masks(w: int, h: int, r: float) -> tuple[np.ndarray, np.ndarray]:
    """(fill, 1px inner outline) anti-aliased masks from a signed distance field."""
    key = (w, h, round(r, 1))
    if key in _rr_cache:
        return _rr_cache[key]
    r = min(r, w / 2, h / 2)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    qx = np.abs(xs - w / 2) - (w / 2 - r)
    qy = np.abs(ys - h / 2) - (h / 2 - r)
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inside = np.minimum(np.maximum(qx, qy), 0)
    sdf = outside + inside - r
    fill = np.clip(0.5 - sdf, 0.0, 1.0)
    outline = np.clip(1.0 - np.abs(sdf + 0.75), 0.0, 1.0)
    if len(_rr_cache) > 256:
        _rr_cache.clear()
    _rr_cache[key] = (fill, outline)
    return fill, outline


def frosted(roi: np.ndarray) -> np.ndarray:
    """Cheap frosted-glass blur: shrink, blur the tiny image, scale back up."""
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.2)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def mix(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """a * (1 - weight) + b * weight with a per-pixel float32 weight (fast C++ path)."""
    weight = np.ascontiguousarray(weight, dtype=np.float32)
    return cv2.blendLinear(np.ascontiguousarray(a), np.ascontiguousarray(b), 1.0 - weight, weight)


_solid_cache: dict = {}


def solid_like(img: np.ndarray, color) -> np.ndarray:
    """A cached solid-colour image matching img's shape (treat as read-only)."""
    key = (img.shape, tuple(int(c) for c in color))
    out = _solid_cache.get(key)
    if out is None:
        if len(_solid_cache) > 64:
            _solid_cache.clear()
        out = np.empty(img.shape, np.uint8)
        out[:] = color
        _solid_cache[key] = out
    return out


def glass_panel(img: np.ndarray, x, y, w, h, r: float | None = None, opacity: float = 0.62,
                tint=Theme.GLASS, border: float = 0.14) -> None:
    """Frosted glass: blurred backdrop + dark tint + hairline border, with rounded corners."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    if w <= 2 or h <= 2:
        return
    if r is None:
        r = h / 2
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    fill, outline = rounded_rect_masks(w, h, r)
    fill = fill[y0 - y:y1 - y, x0 - x:x1 - x]
    outline = outline[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = img[y0:y1, x0:x1]
    glass = cv2.addWeighted(frosted(roi), 1 - opacity, solid_like(roi, tint), opacity, 0)
    out = mix(roi, glass, fill)
    if border > 0:
        out = mix(out, solid_like(out, (255, 255, 255)), outline * border)
    roi[:] = out


def paste_rounded(img: np.ndarray, src: np.ndarray, x: int, y: int, r: float, border: float = 0.22) -> None:
    h, w = src.shape[:2]
    H, W = img.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        return
    fill, outline = rounded_rect_masks(w, h, r)
    roi = img[y:y + h, x:x + w]
    out = mix(roi, src, fill)
    roi[:] = mix(out, solid_like(out, (255, 255, 255)), outline * border)


def pill(img: np.ndarray, text_r: TextRenderer, text: str, x: int, y: int, size: int = 13,
         color=Theme.TEXT, weight: str = "regular", height: int = 34, pad: int = 16,
         anchor: str = "l", opacity: float = 0.62) -> tuple[int, int, int, int]:
    tw, _ = text_r.measure(text, size, weight)
    w = tw + 2 * pad
    if anchor == "c":
        x -= w // 2
    elif anchor == "r":
        x -= w
    glass_panel(img, x, y, w, height, opacity=opacity)
    text_r.draw(img, text, (x + pad, y + height // 2), size, color, weight, anchor="lm")
    return x, y, w, height


def draw_arc(img: np.ndarray, center, radius: float, progress: float, color, thickness: int = 3,
             start_deg: float = -90.0) -> None:
    if progress <= 0:
        return
    c = (int(round(center[0] * 16)), int(round(center[1] * 16)))
    r = int(round(radius * 16))
    end = start_deg + 360.0 * min(progress, 1.0)
    cv2.ellipse(img, c, (r, r), 0, start_deg, end, color, thickness, cv2.LINE_AA, 4)


def fade_region(img: np.ndarray, rect, alpha: float, draw_fn) -> None:
    """Run draw_fn(img) but blend its effect inside rect by alpha (for fade animations)."""
    if alpha >= 0.999:
        draw_fn(img)
        return
    H, W = img.shape[:2]
    x, y, w, h = rect
    x0, y0, x1, y1 = max(int(x), 0), max(int(y), 0), min(int(x + w), W), min(int(y + h), H)
    if x1 <= x0 or y1 <= y0 or alpha <= 0.0:
        return
    before = img[y0:y1, x0:x1].copy()
    draw_fn(img)
    after = img[y0:y1, x0:x1]
    after[:] = cv2.addWeighted(after, alpha, before, 1.0 - alpha, 0)


class Toasts:
    """Short-lived notifications that slide in above the hint bar."""

    def __init__(self) -> None:
        self._items: list[tuple[str, float, float]] = []

    def show(self, text: str, now: float, duration: float = 1.8) -> None:
        self._items = [(text, now, duration)]

    def draw(self, img: np.ndarray, text_r: TextRenderer, now: float) -> None:
        if not self._items:
            return
        text, t0, dur = self._items[-1]
        age = now - t0
        if age > dur:
            self._items.clear()
            return
        a = min(ease_out(age / 0.18), 1.0)
        if age > dur - 0.3:
            a = max(0.0, (dur - age) / 0.3)
        H, W = img.shape[:2]
        tw, _ = text_r.measure(text, 14, "semibold")
        w = tw + 36
        x = W // 2 - w // 2
        y = int(H - 112 + (1 - a) * 10)
        fade_region(img, (x - 2, y - 2, w + 4, 44),
                    a, lambda im: pill(im, text_r, text, W // 2, y, 14, Theme.TEXT, "semibold",
                                       height=40, pad=18, anchor="c", opacity=0.7))
