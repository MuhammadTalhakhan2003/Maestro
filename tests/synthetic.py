"""Synthetic hand landmarks for tests (a hand pointing up, wrist at the origin)."""
from __future__ import annotations

import numpy as np

from maestro.tracker import Hand

CHAINS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
MCP_X = {"index": -45.0, "middle": -15.0, "ring": 15.0, "pinky": 45.0}
INDEX_TIP_OFFSET = np.array([-45.0, -195.0], np.float32)


def make_hand(extended=("index",), pinch: bool = False, label: str = "Right",
              tip_at=None, scale: float = 1.0) -> Hand:
    """Build a hand. If tip_at is given, the index fingertip is placed there."""
    pts = np.zeros((21, 2), np.float32)
    pts[1], pts[2], pts[3], pts[4] = (-30, -20), (-55, -45), (-70, -65), (-80, -85)
    for name, (mcp, pip, dip, tip) in CHAINS.items():
        base = np.array([MCP_X[name], -100.0], np.float32)
        pts[mcp] = base
        if name in extended or (pinch and name == "index"):
            pts[pip], pts[dip], pts[tip] = base + (0, -40), base + (0, -70), base + (0, -95)
        else:
            pts[pip], pts[dip], pts[tip] = base + (0, -30), base + (0, -5), base + (0, 15)
    if pinch:
        pts[4] = pts[8] + (0, 5)
    pts *= scale
    if tip_at is not None:
        pts += np.asarray(tip_at, np.float32) - pts[8]
    return Hand(label, 0.99, pts, np.zeros(21, np.float32))


def draw_hand(tip_at, label="Right", scale=1.0) -> Hand:
    return make_hand(("index",), label=label, tip_at=tip_at, scale=scale)


def hover_hand(tip_at, label="Right") -> Hand:
    return make_hand(("index", "middle"), label=label, tip_at=tip_at)


def palm_hand(tip_at, label="Right") -> Hand:
    return make_hand(("index", "middle", "ring", "pinky"), label=label, tip_at=tip_at)


def fist_hand(tip_at, label="Right") -> Hand:
    return make_hand((), label=label, tip_at=tip_at)


def pinch_hand(pinch_at, label="Right") -> Hand:
    """Pinch with the thumb/index midpoint at pinch_at."""
    h = make_hand((), pinch=True, label=label)
    mid = (h.pts[4] + h.pts[8]) / 2
    h.pts += np.asarray(pinch_at, np.float32) - mid
    return h
