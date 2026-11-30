"""Stroke rendering (ink, neon, calligraphy, prism), compositing and the studio background.

Strokes are drawn into a premultiplied colour layer plus an alpha mask, so they can be
composited over any background (dark studio board, live camera, or transparent PNG).
Neon glow is rendered at quarter resolution and blurred, which is both cheap and soft.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Theme
from .document import Stroke
from .geometry import View

SHIFT = 4                 # sub-pixel precision for OpenCV drawing (1/16 px)
ONE = 1 << SHIFT
GLOW_DOWN = 4             # neon glow resolution divisor


@dataclass
class Layers:
    rgba: np.ndarray             # (H, W, 4) uint8: premultiplied colour + alpha, drawn in one pass
    glow: np.ndarray | None      # additive neon light covering glow_rect, or None
    rect: tuple[int, int, int, int] | None  # (x, y, w, h) region containing ink, None if empty
    glow_rect: tuple[int, int, int, int] | None = None
    prepared: tuple | None = field(default=None, repr=False)  # cached composite inputs

    def full_glow(self) -> np.ndarray | None:
        """Glow as a full-size (H, W, 3) image (used by the exporter)."""
        if self.glow is None:
            return None
        h, w = self.rgba.shape[:2]
        out = np.zeros((h, w, 3), np.uint8)
        x, y, gw, gh = self.glow_rect
        out[y:y + gh, x:x + gw] = self.glow
        return out

    @property
    def color(self) -> np.ndarray:
        return self.rgba[..., :3]

    @property
    def alpha(self) -> np.ndarray:
        return self.rgba[..., 3]


def segment_colors(stroke: Stroke) -> np.ndarray:
    """Per-segment BGR colours, shape (max(1, N-1), 3). Prism cycles hue along the stroke."""
    n = len(stroke.points)
    m = max(1, n - 1)
    if stroke.brush != "rainbow" or n < 2:
        return np.tile(np.array(stroke.color, np.uint8), (m, 1))
    seg = np.linalg.norm(np.diff(stroke.points, axis=0), axis=1)
    mid = np.cumsum(seg) - seg / 2.0
    hue = (stroke.seed + mid * 0.35) % 180.0
    hue = (np.round(hue / 3.0) * 3.0) % 180.0          # quantised -> longer draw runs
    hsv = np.stack([hue, np.full(m, 190.0), np.full(m, 255.0)], axis=1).astype(np.uint8)
    return cv2.cvtColor(hsv.reshape(-1, 1, 3), cv2.COLOR_HSV2BGR).reshape(-1, 3)


def hue_color(hue: float) -> tuple[int, int, int]:
    hsv = np.array([[[hue % 180.0, 190, 255]]], np.uint8)
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_stroke(img: np.ndarray, pts: np.ndarray, widths: np.ndarray, colors: np.ndarray) -> None:
    """Draw a variable-width polyline. Consecutive segments with equal (width, colour)
    are batched into one anti-aliased cv2.polylines call. On a 4-channel image the
    alpha channel is painted in the same call (premultiplied colour + coverage)."""
    p = np.round(np.asarray(pts, np.float64) * ONE).astype(np.int32)
    n = len(p)
    if n == 0:
        return
    four = img.ndim == 3 and img.shape[2] == 4

    def col(c):
        c = tuple(int(v) for v in c)
        return c + (255,) if four else c

    if n == 1 or np.abs(p - p[0]).max() == 0:
        r = int(max(1.0, float(widths[0]) / 2.0) * ONE)
        cv2.circle(img, (int(p[0, 0]), int(p[0, 1])), r, col(colors[0]), -1, cv2.LINE_AA, SHIFT)
        return

    seg_w = (widths[:-1] + widths[1:]) / 2.0
    thick = np.maximum(1, np.round(seg_w)).astype(np.int64)
    packed = colors.astype(np.int64)
    key = (thick << 24) | (packed[:, 0] << 16) | (packed[:, 1] << 8) | packed[:, 2]
    cuts = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(key)]])
    for s, e in zip(starts, ends):
        run = p[s:e + 1].reshape(-1, 1, 2)
        cv2.polylines(img, [run], False, col(colors[s]), int(thick[s]), cv2.LINE_AA, SHIFT)


# ------------------------------------------------------------------ typeset text items
_TEXT = None
_METRICS: dict = {}


def text_renderer():
    global _TEXT
    if _TEXT is None:
        from .ui import TextRenderer
        _TEXT = TextRenderer()
    return _TEXT


def text_metrics(weight: str = "serif") -> tuple[float, float]:
    """(cap top, baseline) as fractions of the font size, measured from a rendered 'H'."""
    if weight not in _METRICS:
        m = text_renderer().sprite("H", 200, weight)
        rows = np.nonzero(m.max(axis=1) > 128)[0]
        _METRICS[weight] = (rows[0] / 200.0, (rows[-1] + 1) / 200.0)
    return _METRICS[weight]


def make_text_stroke(text: str, x: float, cap_top_y: float, cap_height: float, color, group: int,
                     weight: str = "serif") -> Stroke:
    """A text item whose capital letters span [cap_top_y, cap_top_y + cap_height] in world units."""
    cap_top, baseline = text_metrics(weight)
    fs = cap_height / max(baseline - cap_top, 1e-3)
    tw, th = text_renderer().measure(text, 100, weight)
    w, h = tw / 100.0 * fs, th / 100.0 * fs
    top = cap_top_y - cap_top * fs
    pts = np.array([[x, top], [x + w, top + h]], np.float32)
    return Stroke(pts, np.zeros(2, np.float32), tuple(int(c) for c in color), "text", group,
                  text=text, font_size=float(fs))


def draw_text_stroke(img: np.ndarray, st: Stroke, view: View) -> tuple[float, float, float, float] | None:
    """Rasterise a text item into a premultiplied BGRA layer, following the view's zoom and rotation."""
    target = st.font_size * view.scale
    if target < 4:
        return None
    size = int(round(min(target, 420)))
    mask = text_renderer().sprite(st.text, size, "serif")
    k = target / size
    a = view.angle
    ox, oy = view.to_screen(st.points[0])[0]
    A = np.array([[k * math.cos(a), -k * math.sin(a), ox], [k * math.sin(a), k * math.cos(a), oy]])
    mh, mw = mask.shape
    corners = np.array([[0, 0], [mw, 0], [0, mh], [mw, mh]], np.float64) @ A[:, :2].T + A[:, 2]
    H, W = img.shape[:2]
    x0, y0 = max(0, int(corners[:, 0].min()) - 1), max(0, int(corners[:, 1].min()) - 1)
    x1, y1 = min(W, int(math.ceil(corners[:, 0].max())) + 1), min(H, int(math.ceil(corners[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    A_local = A.copy()
    A_local[:, 2] -= (x0, y0)
    m = cv2.warpAffine(mask, A_local, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    roi = img[y0:y1, x0:x1].astype(np.float32)
    m3 = m[..., None]
    roi[..., :3] = roi[..., :3] * (1 - m3) + np.array(st.color, np.float32) * m3
    roi[..., 3] = roi[..., 3] * (1 - m) + 255.0 * m
    img[y0:y1, x0:x1] = roi.astype(np.uint8)
    return x0, y0, x1, y1


def render_strokes(strokes: list[Stroke], view: View, size: tuple[int, int]) -> Layers:
    h, w = size
    rgba = np.zeros((h, w, 4), np.uint8)
    glow_small = None
    s = view.scale
    box = [math.inf, math.inf, -math.inf, -math.inf]

    for st in strokes:
        if len(st.points) == 0:
            continue
        if st.is_text:
            r = draw_text_stroke(rgba, st, view)
            if r is not None:
                box = [min(box[0], r[0]), min(box[1], r[1]), max(box[2], r[2]), max(box[3], r[3])]
            continue
        pts = view.to_screen(st.points)
        widths = st.widths * s
        pad = float(widths.max()) * 2.0 + 4.0
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        if mx[0] < -pad or mx[1] < -pad or mn[0] > w + pad or mn[1] > h + pad:
            continue
        box = [min(box[0], mn[0] - pad), min(box[1], mn[1] - pad),
               max(box[2], mx[0] + pad), max(box[3], mx[1] + pad)]
        cols = segment_colors(st)
        draw_stroke(rgba, pts, widths, cols)
        if st.brush == "neon":
            if glow_small is None:
                glow_small = np.zeros((-(-h // GLOW_DOWN), -(-w // GLOW_DOWN), 3), np.uint8)
            draw_stroke(glow_small, pts / GLOW_DOWN, widths * 2.8 / GLOW_DOWN, cols)
            core = (cols.astype(np.float32) * 0.3 + 255 * 0.7).astype(np.uint8)
            draw_stroke(rgba, pts, np.maximum(widths * 0.42, 1.0), core)

    rect = _box_to_rect(box, w, h)
    glow, glow_rect = _finish_glow(glow_small, rect, w, h)
    return Layers(rgba, glow, rect, glow_rect)


def _box_to_rect(box, w: int, h: int) -> tuple[int, int, int, int] | None:
    if not box[0] < box[2]:
        return None
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(math.ceil(box[2]))), min(h, int(math.ceil(box[3])))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _finish_glow(glow_small, rect, w: int, h: int):
    """Blur + upscale only the region around the ink (in quarter-res cells)."""
    if glow_small is None or rect is None:
        return None, None
    x, y, rw, rh = rect
    g = GLOW_DOWN
    sx0, sy0 = max(0, x // g - 12), max(0, y // g - 12)
    sx1 = min(glow_small.shape[1], -(-(x + rw) // g) + 12)
    sy1 = min(glow_small.shape[0], -(-(y + rh) // g) + 12)
    crop = cv2.GaussianBlur(glow_small[sy0:sy1, sx0:sx1], (0, 0), 2.2)
    gx0, gy0 = sx0 * g, sy0 * g
    gw, gh = min(w, sx1 * g) - gx0, min(h, sy1 * g) - gy0
    up = cv2.resize(crop, ((sx1 - sx0) * g, (sy1 - sy0) * g), interpolation=cv2.INTER_LINEAR)
    return up[:gh, :gw], (gx0, gy0, gw, gh)


def warp_layers(layers: Layers, A: np.ndarray) -> Layers:
    """Apply a 2x3 screen-space transform to already-rendered layers. Used while the
    user is zooming/panning: a fast approximation until the crisp re-render on release."""
    h, w = layers.rgba.shape[:2]
    if layers.rect is None:
        return layers
    rgba = cv2.warpAffine(layers.rgba, A, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    x, y, rw, rh = layers.rect
    corners = np.array([[x, y], [x + rw, y], [x, y + rh], [x + rw, y + rh]], np.float64)
    moved = corners @ A[:, :2].T + A[:, 2]
    rect = _box_to_rect([moved[:, 0].min() - 2, moved[:, 1].min() - 2,
                         moved[:, 0].max() + 2, moved[:, 1].max() + 2], w, h)
    glow, glow_rect = None, None
    if layers.glow is not None:
        gx, gy, gw, gh = layers.glow_rect
        # Express the transform in the glow crop's local coordinates.
        T = np.array([[1, 0, gx], [0, 1, gy], [0, 0, 1]], np.float64)
        A3 = np.vstack([A, [0, 0, 1]]) @ T
        glow = cv2.warpAffine(np.ascontiguousarray(layers.glow), A3[:2], (w, h), flags=cv2.INTER_LINEAR)
        glow_rect = (0, 0, w, h)
    return Layers(rgba, glow, rect, glow_rect)


class LiveCanvas:
    """Incrementally rendered layer for the stroke being drawn: each frame only the newest
    segment is painted, so cost stays flat no matter how long the stroke (or how many
    symmetric copies) gets."""

    def __init__(self, size: tuple[int, int]):
        self.size = size
        h, w = size
        self.rgba = np.zeros((h, w, 4), np.uint8)
        self.glow_small: np.ndarray | None = None
        self.box = [math.inf, math.inf, -math.inf, -math.inf]

    def clear(self) -> None:
        rect = _box_to_rect(self.box, self.size[1], self.size[0])
        if rect is not None:
            x, y, w, h = rect
            self.rgba[y:y + h, x:x + w] = 0
        self.glow_small = None
        self.box = [math.inf, math.inf, -math.inf, -math.inf]

    def draw(self, pts: np.ndarray, widths: np.ndarray, color, neon: bool,
             core_pts: np.ndarray | None = None, core_widths: np.ndarray | None = None) -> None:
        """Paint a short polyline (typically the newest segment). For neon, the bright core
        of the previous segment is repainted too so joints stay seamless."""
        pts = np.asarray(pts, np.float32)
        widths = np.asarray(widths, np.float32)
        colors = np.tile(np.asarray(color, np.uint8), (max(1, len(pts) - 1), 1))
        draw_stroke(self.rgba, pts, widths, colors)
        pad = float(widths.max()) * 2.0 + 4.0
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        self.box = [min(self.box[0], mn[0] - pad), min(self.box[1], mn[1] - pad),
                    max(self.box[2], mx[0] + pad), max(self.box[3], mx[1] + pad)]
        if neon:
            h, w = self.size
            if self.glow_small is None:
                self.glow_small = np.zeros((-(-h // GLOW_DOWN), -(-w // GLOW_DOWN), 3), np.uint8)
            draw_stroke(self.glow_small, pts / GLOW_DOWN, widths * 2.8 / GLOW_DOWN, colors)
            cp = pts if core_pts is None else np.asarray(core_pts, np.float32)
            cw = widths if core_widths is None else np.asarray(core_widths, np.float32)
            core = (np.asarray(color, np.float32) * 0.3 + 255 * 0.7).astype(np.uint8)
            draw_stroke(self.rgba, cp, np.maximum(cw * 0.42, 1.0),
                        np.tile(core, (max(1, len(cp) - 1), 1)))

    def layers(self) -> Layers:
        h, w = self.size
        rect = _box_to_rect(self.box, w, h)
        glow, glow_rect = _finish_glow(self.glow_small, rect, w, h)
        return Layers(self.rgba, glow, rect, glow_rect)


def composite(base: np.ndarray, layers: Layers) -> None:
    """In-place: base = base * (1 - alpha) + color (+ glow), limited to the inked region."""
    if layers.rect is None:
        return
    x, y, w, h = layers.rect
    roi = base[y:y + h, x:x + w]
    if layers.prepared is None:
        src = layers.rgba[y:y + h, x:x + w]
        inv = 255 - src[..., 3]
        layers.prepared = (cv2.merge([inv, inv, inv]), np.ascontiguousarray(src[..., :3]))
    inv3, color = layers.prepared
    roi[:] = cv2.add(cv2.multiply(roi, inv3, scale=1.0 / 255.0), color)
    if layers.glow is not None:
        gx, gy, gw, gh = layers.glow_rect
        groi = base[gy:gy + gh, gx:gx + gw]
        groi[:] = cv2.add(groi, np.ascontiguousarray(layers.glow))


def studio_background(w: int, h: int, seed: int = 7) -> np.ndarray:
    """Deep navy gradient with a soft vignette and fine grain (grain prevents banding)."""
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top = np.array(Theme.BG_TOP, np.float32)
    bottom = np.array(Theme.BG_BOTTOM, np.float32)
    grad = top * (1 - t) + bottom * t
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx / w - 0.5) / 0.75) ** 2 + ((yy / h - 0.42) / 0.85) ** 2
    vignette = 1.0 - 0.45 * np.clip(r2, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 1.1, (h, w, 1)).astype(np.float32)
    img = grad * vignette[..., None] + grain
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_dot_grid(img: np.ndarray, view: View, base_spacing: float = 44.0) -> None:
    """A dot grid that lives in world space, so it zooms/rotates/pans with the canvas."""
    h, w = img.shape[:2]
    corners = view.to_world([[0, 0], [w, 0], [0, h], [w, h]])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    spacing = base_spacing
    while spacing * view.scale < 26:
        spacing *= 2
    while spacing * view.scale > 104:
        spacing /= 2
    ix = np.arange(math.floor(lo[0] / spacing), math.ceil(hi[0] / spacing) + 1)
    iy = np.arange(math.floor(lo[1] / spacing), math.ceil(hi[1] / spacing) + 1)
    if len(ix) * len(iy) > 40000:
        return
    gx, gy = np.meshgrid(ix, iy)
    world = np.stack([gx.ravel() * spacing, gy.ravel() * spacing], axis=1)
    major = ((gx.ravel() % 4) == 0) & ((gy.ravel() % 4) == 0)
    scr = np.round(view.to_screen(world)).astype(np.int32)
    ok = (scr[:, 0] >= 0) & (scr[:, 0] < w - 1) & (scr[:, 1] >= 0) & (scr[:, 1] < h - 1)
    for mask, color in ((ok & ~major, Theme.GRID), (ok & major, Theme.GRID_MAJOR)):
        xs, ys = scr[mask, 0], scr[mask, 1]
        img[ys, xs] = color
        if color is Theme.GRID_MAJOR:
            img[ys + 1, xs] = color
            img[ys, xs + 1] = color
            img[ys + 1, xs + 1] = color
