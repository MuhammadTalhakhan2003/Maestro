"""Floating radial (pie) menu, opened with an open palm and driven by pointing.

Point at a slice and hold still (dwell) to choose it, or pinch to confirm instantly.
The centre button goes back / closes. Drawn with distance fields for crisp AA edges.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .config import Theme
from .ui import TextRenderer, ease_out, frosted, mix, solid_like


@dataclass
class MenuItem:
    label: str
    action: Callable[[], None] | None = None
    children: list["MenuItem"] | None = None
    swatch: tuple[int, int, int] | None = None
    keep_open: bool = False
    is_active: Callable[[], bool] | None = None
    detail: Callable[[], str] | None = None


class RadialMenu:
    INNER = 58.0
    OUTER = 172.0
    REACH = 1.8          # pointer still counts up to OUTER * REACH from the centre
    DWELL = 0.7
    OPEN_ANIM = 0.18
    CLOSE_ANIM = 0.14

    def __init__(self, items: list[MenuItem]):
        self.root = items
        self.stack: list[MenuItem] = []
        self.is_open = False
        self.center = np.zeros(2, np.float32)
        self.hovered: int | str | None = None
        self._hover_since = 0.0
        self._armed = False
        self._arm_target: int | str | None = None
        self._opened_at = -1.0
        self._closed_at = -1.0
        self._geo: dict | None = None

    @property
    def items(self) -> list[MenuItem]:
        return self.stack[-1].children if self.stack else self.root

    @property
    def title(self) -> str:
        return self.stack[-1].label if self.stack else "Menu"

    def open(self, center, now: float, screen: tuple[int, int]) -> None:
        w, h = screen
        m = self.OUTER + 16
        self.center = np.array([np.clip(center[0], m, w - m), np.clip(center[1], m, h - m)], np.float32)
        self.stack = []
        self.is_open = True
        self._opened_at = now
        self.hovered = None
        self._hover_since = now
        # The pointer starts at the centre; nothing fires until it moves to another target.
        self._armed = False
        self._arm_target = "center"

    def close(self, now: float) -> None:
        if self.is_open:
            self.is_open = False
            self._closed_at = now

    def target_at(self, pointer) -> int | str | None:
        d = np.asarray(pointer, np.float32) - self.center
        dist = float(np.hypot(d[0], d[1]))
        if dist < self.INNER:
            return "center"
        if dist > self.OUTER * self.REACH:
            return None
        n = len(self.items)
        step = 2 * math.pi / n
        start = -math.pi / 2 - step / 2
        rel = (math.atan2(d[1], d[0]) - start) % (2 * math.pi)
        return int(rel // step) % n

    def update(self, pointer, pinch_started: bool, now: float) -> str | None:
        """Returns the label of an activated item, if any."""
        if not self.is_open:
            return None
        target = None if pointer is None else self.target_at(pointer)
        if target != self.hovered:
            self.hovered = target
            self._hover_since = now
        if not self._armed and target != self._arm_target:
            self._armed = True
        if target is None:
            return None
        if pinch_started or (self._armed and now - self._hover_since >= self.DWELL):
            return self._activate(target, now)
        return None

    def dwell_progress(self, now: float) -> float:
        if not self._armed or self.hovered is None:
            return 0.0
        return min(1.0, (now - self._hover_since) / self.DWELL)

    def _activate(self, target: int | str, now: float) -> str:
        self._armed = False
        self._arm_target = target
        self._hover_since = now
        if target == "center":
            if self.stack:
                self.stack.pop()
                return "Back"
            self.close(now)
            return "Close"
        item = self.items[target]
        if item.children:
            self.stack.append(item)
            return item.label
        if item.action:
            item.action()
        if not item.keep_open:
            self.close(now)
        return item.label

    def _visibility(self, now: float) -> float:
        if self.is_open:
            return ease_out((now - self._opened_at) / self.OPEN_ANIM)
        if self._closed_at >= 0:
            return max(0.0, 1.0 - (now - self._closed_at) / self.CLOSE_ANIM)
        return 0.0

    def _geometry(self, cx: float, cy: float, s: float, n: int, W: int, H: int) -> dict:
        """Distance-field masks for the menu; cached because they only change while animating."""
        key = (round(cx), round(cy), round(s, 3), n, W, H)
        if self._geo is not None and self._geo["key"] == key:
            return self._geo
        ro, ri = self.OUTER * s, self.INNER * s
        pad = int(ro) + 4
        x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
        x1, y1 = min(W, int(cx) + pad), min(H, int(cy) + pad)
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
        dx, dy = xs - cx, ys - cy
        dist = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)
        step = 2 * math.pi / n
        start = -math.pi / 2 - step / 2
        rel = np.mod(ang - start, 2 * math.pi)
        idx = np.floor(rel / step).astype(np.int32) % n
        within = rel - idx * step
        edge_px = np.minimum(within, step - within) * dist

        disc = np.clip(ro - dist + 0.5, 0, 1)
        ring = disc * np.clip(dist - ri + 0.5, 0, 1)
        center = np.clip(ri - dist + 0.5, 0, 1)
        separators = ring * np.clip(1.0 - edge_px, 0, 1)
        lines = (np.clip(1 - np.abs(dist - ro), 0, 1) * 0.22 + np.clip(1 - np.abs(dist - ri), 0, 1) * 0.18
                 + separators * 0.10)
        self._geo = {
            "key": key, "rect": (x0, y0, x1, y1), "dist": dist, "ang": ang, "idx": idx,
            "within": within, "step": step, "ro": ro, "ri": ri, "s": s,
            "disc": disc.astype(np.float32), "ring": (ring * np.clip(edge_px - 1.0, 0, 1)).astype(np.float32),
            "center": center.astype(np.float32), "lines": lines.astype(np.float32),
        }
        return self._geo

    def draw(self, img: np.ndarray, text: TextRenderer, now: float) -> None:
        vis = self._visibility(now)
        if vis <= 0.0:
            return
        H, W = img.shape[:2]
        items = self.items
        n = len(items)
        cx, cy = float(self.center[0]), float(self.center[1])
        g = self._geometry(cx, cy, 0.86 + 0.14 * vis, n, W, H)
        x0, y0, x1, y1 = g["rect"]
        ro, ri, s, step = g["ro"], g["ri"], g["s"], g["step"]
        start = -math.pi / 2 - step / 2
        roi = img[y0:y1, x0:x1]

        glass = cv2.addWeighted(frosted(roi), 0.34, solid_like(roi, Theme.GLASS), 0.66, 0)
        out = mix(roi, glass, g["disc"] * vis)
        accent = solid_like(out, Theme.ACCENT)

        prog = self.dwell_progress(now)
        if isinstance(self.hovered, int):
            sel = g["ring"] * (g["idx"] == self.hovered)
            out = mix(out, accent, sel * (0.30 * vis))
            if prog > 0:
                dist = g["dist"]
                band = np.clip(ro - 2 - dist + 0.5, 0, 1) * np.clip(dist - (ro - 7) + 0.5, 0, 1)
                out = mix(out, accent, band * sel * (g["within"] <= prog * step) * vis)
        elif self.hovered == "center":
            out = mix(out, accent, g["center"] * (0.22 * vis))
            if prog > 0:
                dist = g["dist"]
                band = np.clip(ri - 8 * s - dist + 0.5, 0, 1) * np.clip(dist - (ri - 12 * s) + 0.5, 0, 1)
                sweep = np.mod(g["ang"] + math.pi / 2, 2 * math.pi) <= prog * 2 * math.pi
                out = mix(out, accent, band * sweep * vis)

        roi[:] = mix(out, solid_like(out, (255, 255, 255)), g["lines"] * vis)

        # Labels
        label_size = 15 if n < 10 else 14
        r_mid = (ri + ro) / 2 + 4 * s
        for i, item in enumerate(items):
            a = start + (i + 0.5) * step
            px, py = cx + r_mid * math.cos(a), cy + r_mid * math.sin(a)
            active = bool(item.is_active and item.is_active())
            color = Theme.ACCENT if (active or self.hovered == i) else Theme.TEXT
            if item.swatch is not None:
                c = (int(px * 16), int((py - 8) * 16))
                cv2.circle(img, c, int(13 * s * 16), item.swatch, -1, cv2.LINE_AA, 4)
                if active:
                    cv2.circle(img, c, int(18 * s * 16), Theme.ACCENT, 2, cv2.LINE_AA, 4)
                text.draw(img, item.label, (px, py + 16), 12, color, anchor="cm", alpha=vis)
            else:
                detail = item.detail() if item.detail else None
                dy_label = -8 if detail else 0
                text.draw(img, item.label, (px, py + dy_label), label_size, color, "semibold", anchor="cm",
                          alpha=vis)
                if detail:
                    text.draw(img, detail, (px, py + 12), 11, Theme.TEXT_DIM, anchor="cm", alpha=vis)
                elif active:
                    cv2.circle(img, (int(px * 16), int((py + 14) * 16)), 3 * 16, Theme.ACCENT, -1, cv2.LINE_AA, 4)

        text.draw(img, self.title.upper(), (cx, cy - 9), 11, Theme.ACCENT, "semibold",
                  anchor="cm", alpha=vis, tracking=2)
        text.draw(img, "Back" if self.stack else "Close", (cx, cy + 10), 13, Theme.TEXT_DIM,
                  anchor="cm", alpha=vis)
