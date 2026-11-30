"""Shape perfection: turns a hand-drawn stroke into a clean line, circle, ellipse,
rectangle or triangle using contour analysis (approxPolyDP, fill ratio, circularity)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import path_length


@dataclass
class ShapeMatch:
    name: str
    points: np.ndarray  # (N, 2) clean shape outline


def _ellipse_points(cx, cy, ax, ay, angle_deg, start=0.0, n=120) -> np.ndarray:
    t = np.linspace(start, start + 2 * math.pi, n)
    th = math.radians(angle_deg)
    x = cx + ax * np.cos(t) * math.cos(th) - ay * np.sin(t) * math.sin(th)
    y = cy + ax * np.cos(t) * math.sin(th) + ay * np.sin(t) * math.cos(th)
    return np.stack([x, y], axis=1).astype(np.float32)


def _snap_axis(box: np.ndarray, tolerance_deg: float = 10.0) -> np.ndarray:
    """Rotate a nearly-axis-aligned rectangle so it is exactly axis-aligned."""
    edge = box[1] - box[0]
    ang = math.degrees(math.atan2(edge[1], edge[0])) % 90.0
    delta = -ang if ang < 45 else 90.0 - ang
    if abs(delta) > tolerance_deg:
        return box
    c = box.mean(axis=0)
    a = math.radians(delta)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    return ((box - c) @ r.T + c).astype(np.float32)


def _close(poly: np.ndarray) -> np.ndarray:
    return np.vstack([poly, poly[:1]]).astype(np.float32)


def recognize(points: np.ndarray) -> ShapeMatch | None:
    pts = np.asarray(points, np.float32)
    if len(pts) < 6:
        return None
    length = path_length(pts)
    if length < 40:
        return None
    start, end = pts[0], pts[-1]
    chord = float(np.linalg.norm(end - start))

    # Straight line: every point close to the start-end segment.
    if chord > 0.6 * length:
        dev = point_segment_distances_to_line(pts, start, end)
        if dev.max() < max(6.0, 0.07 * chord):
            return ShapeMatch("Line", np.linspace(start, end, 24).astype(np.float32))

    # Closed shapes only from here.
    if chord > 0.25 * length:
        return None

    contour = pts.reshape(-1, 1, 2)
    area = abs(cv2.contourArea(contour))
    perimeter = length + chord
    if area < 1.0:
        return None
    circularity = 4 * math.pi * area / (perimeter ** 2)

    rect = cv2.minAreaRect(contour)
    (rw, rh) = rect[1]
    fill = area / max(rw * rh, 1e-6)

    approx = cv2.approxPolyDP(contour, 0.035 * perimeter, True).reshape(-1, 2)
    if len(approx) != 3 and fill < 0.65:
        approx = cv2.approxPolyDP(contour, 0.08 * perimeter, True).reshape(-1, 2)

    if len(approx) == 3 and fill < 0.72:
        return ShapeMatch("Triangle", _close(approx.astype(np.float32)))

    if fill >= 0.86:
        box = _snap_axis(cv2.boxPoints(rect).astype(np.float32))
        return ShapeMatch("Rectangle", _close(box))

    if circularity >= 0.70 and len(pts) >= 5:
        (cx, cy), (ma, mb), ang = cv2.fitEllipse(contour)
        start_angle = math.atan2(start[1] - cy, start[0] - cx)
        if min(ma, mb) / max(ma, mb, 1e-6) > 0.82:
            r = (ma + mb) / 4.0
            return ShapeMatch("Circle", _ellipse_points(cx, cy, r, r, 0.0, start_angle))
        return ShapeMatch("Ellipse", _ellipse_points(cx, cy, ma / 2, mb / 2, ang))

    return None


def point_segment_distances_to_line(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Perpendicular distance of each point to the infinite line through a and b."""
    d = b - a
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return np.linalg.norm(pts - a, axis=1)
    return np.abs(d[0] * (pts[:, 1] - a[1]) - d[1] * (pts[:, 0] - a[0])) / n
