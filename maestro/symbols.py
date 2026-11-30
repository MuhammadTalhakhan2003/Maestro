"""Doodle-to-icon recognition with the $P point-cloud recogniser.

Vatavu, Anthony & Wobbrock, "Gestures as Point Clouds: A $P Recognizer for User Interface
Prototypes" (ICMI 2012). Strokes are compared as unordered point clouds, so the drawing
direction and starting point do not matter. Templates are generated mathematically; each
one is also the clean icon that replaces the user's sketch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import path_length, resample

N_POINTS = 32
ACCEPT = 0.10    # mean matched distance (normalised units) below which a symbol may be accepted
MARGIN = 0.80    # ...and it must be at most this fraction of the best basic-shape distance


def _poly(points, n: int = 160) -> np.ndarray:
    return resample(np.asarray(points, np.float32), n)


def _star() -> np.ndarray:
    pts = []
    for k in (0, 2, 4, 1, 3, 0):
        a = -math.pi / 2 + k * 2 * math.pi / 5
        pts.append((math.cos(a), math.sin(a)))
    return _poly(pts)


def _heart() -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, 200)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([x, y], 1).astype(np.float32)


def _arrow(angle: float) -> np.ndarray:
    base = np.array([(-1, 0), (1, 0), (0.55, -0.4), (1, 0), (0.55, 0.4)], np.float32)
    c, s = math.cos(angle), math.sin(angle)
    return _poly(base @ np.array([[c, s], [-s, c]], np.float32))


def _check() -> np.ndarray:
    return _poly([(0, 0.55), (0.35, 0.95), (1.1, -0.1)])


def _lightning() -> np.ndarray:
    return _poly([(0.55, 0), (0.15, 0.55), (0.5, 0.52), (0.3, 1.1), (0.85, 0.42), (0.5, 0.45), (0.8, 0)])


def _spiral() -> np.ndarray:
    t = np.linspace(0, 5 * math.pi, 220)
    r = t / (5 * math.pi)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1).astype(np.float32)


def _infinity() -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, 200)
    d = 1 + np.sin(t) ** 2
    return np.stack([np.cos(t) / d, np.sin(t) * np.cos(t) / d], 1).astype(np.float32)


TEMPLATES: list[tuple[str, np.ndarray]] = [
    ("Star", _star()),
    ("Heart", _heart()),
    ("Arrow", _arrow(0.0)),
    ("Arrow", _arrow(math.pi)),
    ("Arrow", _arrow(math.pi / 2)),
    ("Arrow", _arrow(-math.pi / 2)),
    ("Check", _check()),
    ("Lightning", _lightning()),
    ("Spiral", _spiral()),
    ("Infinity", _infinity()),
]


def normalize(points: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    """Resample, scale uniformly to a unit box, centre on the centroid."""
    p = resample(np.asarray(points, np.float32).reshape(-1, 2), n).astype(np.float64)
    mn, mx = p.min(axis=0), p.max(axis=0)
    p = (p - mn) / max(float((mx - mn).max()), 1e-9)
    return p - p.mean(axis=0)


def _cloud_distance(a: np.ndarray, b: np.ndarray, d: np.ndarray, start: int) -> float:
    n = len(a)
    matched = np.zeros(n, bool)
    total = 0.0
    for k in range(n):
        i = (start + k) % n
        row = np.where(matched, np.inf, d[i])
        j = int(np.argmin(row))
        matched[j] = True
        total += (1.0 - k / n) * row[j]
    return total


def greedy_cloud_match(a: np.ndarray, b: np.ndarray) -> float:
    """$P distance (lower is better), normalised to a mean per-point distance."""
    n = len(a)
    d_ab = np.linalg.norm(a[:, None] - b[None], axis=2)
    d_ba = d_ab.T
    step = max(1, int(n ** 0.5))
    best = min(min(_cloud_distance(a, b, d_ab, i), _cloud_distance(b, a, d_ba, i)) for i in range(0, n, step))
    return best / (n * (n + 1) / (2 * n))  # divide by the sum of weights


def _ellipse(rx: float, ry: float) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, 160)
    return np.stack([rx * np.cos(t), ry * np.sin(t)], 1).astype(np.float32)


# Basic shapes act as "rejectors": if a sketch is closest to one of these, it is left to the
# geometric shape recogniser instead of being mistaken for a symbol.
REJECTORS: list[tuple[str, np.ndarray]] = [
    ("_circle", _ellipse(1, 1)),
    ("_ellipse", _ellipse(2, 1)),
    ("_ellipse", _ellipse(1, 2)),
    ("_rect", _poly([(0, 0), (2, 0), (2, 1), (0, 1), (0, 0)])),
    ("_square", _poly([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])),
    ("_triangle", _poly([(0, 1), (0.5, 0), (1, 1), (0, 1)])),
    ("_line", _poly([(0, 0), (1, 0.05)])),
    ("_line", _poly([(0, 0), (0.05, 1)])),
    ("_line", _poly([(0, 0), (1, 1)])),
    ("_zigzag", _poly([(0, 0), (1, 1), (2, 0), (3, 1), (4, 0)])),
    ("_corner", _poly([(0, 0), (0, 1), (0.7, 1)])),
    ("_corner", _poly([(0, 1), (0.7, 1), (0.7, 0)])),
    ("_corner", _poly([(0, 0), (0.7, 0), (0.7, 1)])),
    ("_corner", _poly([(0.7, 0), (0, 0), (0, 1)])),
    ("_caret", _poly([(0, 1), (0.5, 0), (1, 1)])),
    ("_wave", np.stack([np.linspace(0, 6, 160), np.sin(np.linspace(0, 6 * math.pi, 160))], 1).astype(np.float32)),
]

_NORMALIZED = [(name, normalize(pts), pts) for name, pts in TEMPLATES + REJECTORS]


@dataclass
class SymbolMatch:
    name: str
    score: float           # lower is better
    points: np.ndarray     # the clean icon, fitted to the sketch


def _fit(icon: np.ndarray, sketch: np.ndarray) -> np.ndarray:
    """Place the clean icon over the sketch: same centre, same longest side."""
    imn, imx = icon.min(axis=0), icon.max(axis=0)
    smn, smx = sketch.min(axis=0), sketch.max(axis=0)
    scale = float((smx - smn).max()) / max(float((imx - imn).max()), 1e-9)
    return ((icon - (imn + imx) / 2) * scale + (smn + smx) / 2).astype(np.float32)


def match_symbol(points: np.ndarray) -> SymbolMatch | None:
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if len(pts) < 8 or path_length(pts) < 60:
        return None
    cloud = normalize(pts)
    scored = sorted(((greedy_cloud_match(cloud, tpl), name, raw) for name, tpl, raw in _NORMALIZED),
                    key=lambda x: x[0])
    score, name, raw = scored[0]
    if score > ACCEPT or name.startswith("_"):
        return None
    # Margin rule: must beat the closest basic shape clearly, not just narrowly.
    nearest_basic = next(s for s, n, _ in scored if n.startswith("_"))
    if score > MARGIN * nearest_basic:
        return None
    return SymbolMatch(name, score, _fit(raw, pts))
