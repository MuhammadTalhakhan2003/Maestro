"""Gesture recognition from hand landmarks, with hysteresis, debouncing and smoothing.

Finger state uses joint angles (rotation-invariant) instead of "tip above knuckle"
tests, so gestures keep working when the hand is tilted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .filters import OneEuroFilter
from .tracker import INDEX_TIP, THUMB_TIP, WRIST, Hand


class Gesture(str, Enum):
    NONE = "none"
    DRAW = "draw"      # index finger only
    HOVER = "hover"    # index + middle
    PINCH = "pinch"    # thumb tip touching index tip
    PALM = "palm"      # all four fingers open
    FIST = "fist"      # all four fingers curled


PINCH_ENTER = 0.26   # thumb-index distance / palm size to start a pinch
PINCH_EXIT = 0.40    # ...and to release it (hysteresis prevents flicker)

FINGER_CHAINS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at b (degrees) between segments b->a and b->c. 180 = perfectly straight."""
    v1, v2 = a - b, c - b
    n = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if n < 1e-6:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def finger_extended(pts: np.ndarray, chain: tuple[int, int, int, int]) -> bool:
    mcp, pip, _dip, tip = chain
    straight = joint_angle(pts[mcp], pts[pip], pts[tip]) > 140.0
    reaching = np.linalg.norm(pts[tip] - pts[WRIST]) > np.linalg.norm(pts[pip] - pts[WRIST])
    return bool(straight and reaching)


def extended_fingers(pts: np.ndarray) -> dict[str, bool]:
    return {name: finger_extended(pts, chain) for name, chain in FINGER_CHAINS.items()}


def pinch_ratio(hand: Hand) -> float:
    return float(np.linalg.norm(hand.pts[THUMB_TIP] - hand.pts[INDEX_TIP])) / hand.palm_size


def classify(hand: Hand, was_pinching: bool = False) -> tuple[Gesture, bool]:
    """Return (gesture, is_pinching). `was_pinching` drives the pinch hysteresis."""
    pts = hand.pts
    palm = hand.palm_size
    # In a fist the curled index tip sits near the thumb; requiring the index tip to be
    # away from the wrist stops a fist from reading as a pinch.
    index_out = np.linalg.norm(pts[INDEX_TIP] - pts[WRIST]) > 0.95 * palm
    threshold = PINCH_EXIT if was_pinching else PINCH_ENTER
    if index_out and pinch_ratio(hand) < threshold:
        return Gesture.PINCH, True

    ext = extended_fingers(pts)
    count = sum(ext.values())
    if count == 4:
        g = Gesture.PALM
    elif ext["index"] and not (ext["middle"] or ext["ring"] or ext["pinky"]):
        g = Gesture.DRAW
    elif ext["index"] and ext["middle"] and not (ext["ring"] or ext["pinky"]):
        g = Gesture.HOVER
    elif count == 0:
        g = Gesture.FIST
    else:
        g = Gesture.NONE
    return g, False


@dataclass
class HandReading:
    key: str
    hand: Hand
    gesture: Gesture      # debounced gesture
    raw: Gesture          # this frame's raw classification
    previous: Gesture     # debounced gesture on the previous frame
    pointer: np.ndarray   # smoothed index fingertip
    pinch_point: np.ndarray  # smoothed thumb/index midpoint

    def started(self, gesture: Gesture) -> bool:
        return self.gesture == gesture and self.previous != gesture


class SwipeDetector:
    """Dynamic gesture: a quick sideways hand movement (used to change slides).

    Fires when the hand travels more than `min_frac` of the screen width horizontally within
    `window` seconds while staying mostly level, then waits `cooldown` seconds.
    """

    def __init__(self, window: float = 0.4, min_frac: float = 0.22, cooldown: float = 0.7):
        self.window = window
        self.min_frac = min_frac
        self.cooldown = cooldown
        self._hist: list[tuple[float, float, float]] = []
        self._ready_at = 0.0

    def reset(self) -> None:
        self._hist.clear()

    def speed(self) -> float:
        """Recent hand speed in px/s (0 if unknown)."""
        if len(self._hist) < 2:
            return 0.0
        (t0, x0, y0), (t1, x1, y1) = self._hist[-2], self._hist[-1]
        return math.hypot(x1 - x0, y1 - y0) / max(t1 - t0, 1e-3)

    def update(self, point, now: float, screen_width: float) -> int:
        """Returns -1 (swipe left), +1 (swipe right) or 0."""
        self._hist.append((now, float(point[0]), float(point[1])))
        while self._hist and now - self._hist[0][0] > self.window:
            self._hist.pop(0)
        if now < self._ready_at or len(self._hist) < 3:
            return 0
        _, x0, y0 = self._hist[0]
        _, x1, y1 = self._hist[-1]
        dx, dy = x1 - x0, y1 - y0
        if abs(dx) > self.min_frac * screen_width and abs(dy) < 0.6 * abs(dx):
            self._hist.clear()
            self._ready_at = now + self.cooldown
            return 1 if dx > 0 else -1
        return 0


@dataclass
class _Track:
    pointer_filter: OneEuroFilter
    pinch_filter: OneEuroFilter
    pinching: bool = False
    candidate: Gesture = Gesture.NONE
    count: int = 0
    stable: Gesture = Gesture.NONE
    last_seen: float = 0.0
    extra: dict = field(default_factory=dict)


class GestureEngine:
    def __init__(self, hold_frames: int = 2, forget_after: float = 0.5,
                 min_cutoff: float = 1.4, beta: float = 0.012):
        self.hold_frames = hold_frames
        self.forget_after = forget_after
        self._filter_args = (min_cutoff, beta)
        self._tracks: dict[str, _Track] = {}

    def _new_track(self) -> _Track:
        mc, beta = self._filter_args
        return _Track(OneEuroFilter(mc, beta), OneEuroFilter(mc, beta))

    def update(self, hands: list[Hand], now: float) -> list[HandReading]:
        readings: list[HandReading] = []
        used: set[str] = set()
        for hand in sorted(hands, key=lambda h: h.label):
            key = hand.label if hand.label not in used else f"{hand.label}#2"
            used.add(key)

            track = self._tracks.get(key)
            if track is None or now - track.last_seen > self.forget_after:
                track = self._new_track()
                self._tracks[key] = track
            track.last_seen = now

            raw, track.pinching = classify(hand, track.pinching)
            if raw == track.candidate:
                track.count += 1
            else:
                track.candidate, track.count = raw, 1
            previous = track.stable
            if track.count >= self.hold_frames:
                track.stable = raw

            pointer = track.pointer_filter(hand.pts[INDEX_TIP], now)
            pinch_pt = track.pinch_filter((hand.pts[THUMB_TIP] + hand.pts[INDEX_TIP]) / 2.0, now)
            readings.append(HandReading(key, hand, track.stable, raw, previous, pointer, pinch_pt))

        self._tracks = {k: t for k, t in self._tracks.items() if now - t.last_seen <= self.forget_after}
        return readings
