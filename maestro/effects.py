"""Lightweight additive particle system (sparkles while drawing, bursts on shape snaps)."""
from __future__ import annotations

import math

import cv2
import numpy as np


class Particles:
    def __init__(self, capacity: int = 500, seed: int | None = None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.max_life = np.zeros(0, np.float32)
        self.color = np.zeros((0, 3), np.float32)
        self.size = np.zeros(0, np.float32)

    def __len__(self) -> int:
        return len(self.life)

    def emit(self, p, color, n: int = 2, speed: float = 55.0, life: float = 0.7) -> None:
        if n <= 0:
            return
        ang = self.rng.uniform(0, 2 * math.pi, n)
        spd = self.rng.uniform(0.3, 1.0, n) * speed
        vel = np.stack([np.cos(ang) * spd, np.sin(ang) * spd - 25.0], axis=1)
        pos = np.repeat(np.asarray(p, np.float32).reshape(1, 2), n, axis=0)
        pos += self.rng.normal(0, 2.0, (n, 2))
        lives = self.rng.uniform(0.5, 1.0, n) * life
        self._append(pos, vel, lives, np.tile(np.asarray(color, np.float32), (n, 1)),
                     self.rng.uniform(1.0, 2.4, n))

    def burst(self, points, color, n: int = 60, speed: float = 90.0) -> None:
        pts = np.asarray(points, np.float32).reshape(-1, 2)
        if len(pts) == 0:
            return
        pick = pts[self.rng.integers(0, len(pts), n)]
        ang = self.rng.uniform(0, 2 * math.pi, n)
        spd = self.rng.uniform(0.2, 1.0, n) * speed
        vel = np.stack([np.cos(ang) * spd, np.sin(ang) * spd], axis=1)
        lives = self.rng.uniform(0.4, 0.9, n)
        self._append(pick, vel, lives, np.tile(np.asarray(color, np.float32), (n, 1)),
                     self.rng.uniform(1.0, 2.6, n))

    def _append(self, pos, vel, life, color, size) -> None:
        self.pos = np.vstack([self.pos, pos]).astype(np.float32)[-self.capacity:]
        self.vel = np.vstack([self.vel, vel]).astype(np.float32)[-self.capacity:]
        self.life = np.concatenate([self.life, life]).astype(np.float32)[-self.capacity:]
        self.max_life = np.concatenate([self.max_life, life]).astype(np.float32)[-self.capacity:]
        self.color = np.vstack([self.color, color]).astype(np.float32)[-self.capacity:]
        self.size = np.concatenate([self.size, size]).astype(np.float32)[-self.capacity:]

    def update(self, dt: float) -> None:
        if not len(self):
            return
        self.pos += self.vel * dt
        self.vel *= math.exp(-2.5 * dt)
        self.vel[:, 1] -= 18.0 * dt   # embers drift upward
        self.life -= dt
        keep = self.life > 0
        if not keep.all():
            for name in ("pos", "vel", "life", "max_life", "color", "size"):
                setattr(self, name, getattr(self, name)[keep])

    def draw(self, img: np.ndarray) -> None:
        if not len(self):
            return
        H, W = img.shape[:2]
        x0, y0 = np.floor(self.pos.min(axis=0) - 4).astype(int)
        x1, y1 = np.ceil(self.pos.max(axis=0) + 4).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        overlay = np.zeros_like(roi)
        fade = np.clip(self.life / np.maximum(self.max_life, 1e-6), 0, 1)
        for (x, y), c, r, f in zip(self.pos, self.color, self.size, fade):
            col = (int(c[0] * f), int(c[1] * f), int(c[2] * f))
            cv2.circle(overlay, (int((x - x0) * 16), int((y - y0) * 16)), int(r * 16), col, -1, cv2.LINE_AA, 4)
        roi[:] = cv2.add(roi, overlay)
