"""Geometry helpers: the zoom/rotate/pan view transform, smoothing and symmetry."""
from __future__ import annotations

import math

import numpy as np


def point_segment_distances(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from point p to each segment a[i]-b[i]."""
    ab = b - a
    ap = p - a
    denom = np.einsum("ij,ij->i", ab, ab)
    t = np.einsum("ij,ij->i", ap, ab) / np.maximum(denom, 1e-9)
    t = np.clip(t, 0.0, 1.0)
    proj = a + ab * t[:, None]
    return np.linalg.norm(p - proj, axis=1)


def path_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def chaikin(points: np.ndarray, widths: np.ndarray, iterations: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Corner-cutting subdivision: turns a jagged polyline into a smooth curve (endpoints kept)."""
    pts = np.asarray(points, np.float32)
    w = np.asarray(widths, np.float32)
    for _ in range(iterations):
        if len(pts) < 3:
            break
        p0, p1 = pts[:-1], pts[1:]
        w0, w1 = w[:-1], w[1:]
        new_p = np.empty((2 * len(p0), 2), np.float32)
        new_p[0::2] = 0.75 * p0 + 0.25 * p1
        new_p[1::2] = 0.25 * p0 + 0.75 * p1
        new_w = np.empty(2 * len(w0), np.float32)
        new_w[0::2] = 0.75 * w0 + 0.25 * w1
        new_w[1::2] = 0.25 * w0 + 0.75 * w1
        pts = np.vstack([pts[:1], new_p, pts[-1:]])
        w = np.concatenate([w[:1], new_w, w[-1:]])
    return pts, w


def resample(points: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to n points evenly spaced by arc length."""
    pts = np.asarray(points, np.float32)
    if len(pts) < 2:
        return np.repeat(pts[:1], n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 1e-9:
        return np.repeat(pts[:1], n, axis=0)
    targets = np.linspace(0.0, cum[-1], n)
    x = np.interp(targets, cum, pts[:, 0])
    y = np.interp(targets, cum, pts[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def symmetric_copies(points: np.ndarray, center: np.ndarray, rotations: int = 1,
                     mirror: bool = False) -> list[np.ndarray]:
    """All symmetric copies of a stroke: `rotations`-fold rotational symmetry, optionally mirrored."""
    pts = np.asarray(points, np.float32)
    c = np.asarray(center, np.float32)
    bases = [pts]
    if mirror:
        m = pts.copy()
        m[:, 0] = 2.0 * c[0] - m[:, 0]
        bases.append(m)
    rotations = max(1, int(rotations))
    out = []
    for k in range(rotations):
        a = 2.0 * math.pi * k / rotations
        r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
        for b in bases:
            out.append(((b - c) @ r.T + c).astype(np.float32))
    return out


def _translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float64)


def _rotate_scale(angle: float, k: float) -> np.ndarray:
    c, s = math.cos(angle) * k, math.sin(angle) * k
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


class View:
    """Similarity transform world -> screen. Strokes live in world space, so the
    canvas can be zoomed, rotated and panned without touching the stroke data."""

    MIN_SCALE = 0.25
    MAX_SCALE = 6.0

    def __init__(self) -> None:
        self.version = 0
        self.M = np.eye(3)

    def reset(self) -> None:
        self.set_matrix(np.eye(3))

    def set_matrix(self, m: np.ndarray) -> None:
        self.M = np.asarray(m, np.float64).copy()
        self.version += 1

    @property
    def scale(self) -> float:
        return math.sqrt(abs(np.linalg.det(self.M[:2, :2])))

    @property
    def angle(self) -> float:
        return math.atan2(self.M[1, 0], self.M[0, 0])

    def to_screen(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        return (p @ self.M[:2, :2].T + self.M[:2, 2]).astype(np.float32)

    def to_world(self, pts) -> np.ndarray:
        inv = np.linalg.inv(self.M)
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        return (p @ inv[:2, :2].T + inv[:2, 2]).astype(np.float32)

    def vec_to_world(self, v) -> np.ndarray:
        return (np.linalg.inv(self.M[:2, :2]) @ np.asarray(v, np.float64)).astype(np.float32)

    def pan(self, dx: float, dy: float) -> None:
        self.set_matrix(_translate(dx, dy) @ self.M)

    def pinch(self, a0, b0, a1, b1) -> None:
        """Update from a two-finger gesture: the pair (a0, b0) moved to (a1, b1) on screen."""
        a0, b0, a1, b1 = (np.asarray(v, np.float64) for v in (a0, b0, a1, b1))
        v0, v1 = b0 - a0, b1 - a1
        d0, d1 = np.linalg.norm(v0), np.linalg.norm(v1)
        if d0 < 1.0 or d1 < 1.0:
            return
        k = d1 / d0
        new_scale = float(np.clip(self.scale * k, self.MIN_SCALE, self.MAX_SCALE))
        k = new_scale / self.scale
        phi = math.atan2(v1[1], v1[0]) - math.atan2(v0[1], v0[0])
        m0, m1 = (a0 + b0) / 2, (a1 + b1) / 2
        s = _translate(*m1) @ _rotate_scale(phi, k) @ _translate(-m0[0], -m0[1])
        self.set_matrix(s @ self.M)

    def snap_rotation(self, pivot, threshold_deg: float = 4.0) -> None:
        """Nearly-straight canvases snap back to exactly 0 degrees."""
        ang = self.angle
        if 0.0 < abs(math.degrees(ang)) < threshold_deg:
            px, py = float(pivot[0]), float(pivot[1])
            s = _translate(px, py) @ _rotate_scale(-ang, 1.0) @ _translate(-px, -py)
            self.set_matrix(s @ self.M)
