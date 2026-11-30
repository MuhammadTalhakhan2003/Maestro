"""Vector document model: strokes plus an undo/redo command history."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import point_segment_distances

_ids = itertools.count(1)


@dataclass(eq=False)
class Stroke:
    points: np.ndarray            # (N, 2) world coordinates
    widths: np.ndarray            # (N,) world-space widths
    color: tuple[int, int, int]   # BGR
    brush: str
    group: int                    # symmetric copies share a group
    shape: str | None = None      # set when perfected into a shape
    seed: float = 0.0             # hue offset for the prism brush
    text: str | None = None       # typeset text item: points = [top-left, bottom-right]
    font_size: float = 0.0        # world-space font size for text items
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def is_text(self) -> bool:
        return self.text is not None

    def bounds(self) -> tuple[float, float, float, float]:
        pad = float(self.widths.max()) / 2.0 if len(self.widths) else 0.0
        mn = self.points.min(axis=0) - pad
        mx = self.points.max(axis=0) + pad
        return float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])

    def translate(self, delta) -> None:
        self.points = (self.points + np.asarray(delta, np.float32)).astype(np.float32)

    def distance_to(self, p) -> float:
        """Distance from p to the stroke's painted edge (<= 0 means inside the ink)."""
        p = np.asarray(p, np.float32)
        if self.is_text:
            (x0, y0), (x1, y1) = self.points[0], self.points[-1]
            dx = max(x0 - p[0], 0.0, p[0] - x1)
            dy = max(y0 - p[1], 0.0, p[1] - y1)
            if dx == 0 and dy == 0:
                return -1.0
            return float(math.hypot(dx, dy))
        if len(self.points) == 1:
            return float(np.linalg.norm(p - self.points[0]) - self.widths[0] / 2.0)
        d = point_segment_distances(p, self.points[:-1], self.points[1:])
        half = (self.widths[:-1] + self.widths[1:]) / 4.0
        return float((d - half).min())


class Command:
    label = ""

    def apply(self, doc: "Document") -> None:
        raise NotImplementedError

    def revert(self, doc: "Document") -> None:
        raise NotImplementedError


class AddStrokes(Command):
    label = "Draw"

    def __init__(self, strokes: list[Stroke]):
        self.strokes = list(strokes)

    def apply(self, doc):
        doc.strokes.extend(self.strokes)

    def revert(self, doc):
        ids = {s.id for s in self.strokes}
        doc.strokes = [s for s in doc.strokes if s.id not in ids]


class RemoveStrokes(Command):
    """`removed` holds (index_at_removal_time, stroke) in removal order."""
    label = "Erase"

    def __init__(self, removed: list[tuple[int, Stroke]]):
        self.removed = list(removed)

    def apply(self, doc):
        for idx, stroke in self.removed:
            if 0 <= idx < len(doc.strokes) and doc.strokes[idx] is stroke:
                doc.strokes.pop(idx)
            else:
                doc.strokes = [s for s in doc.strokes if s is not stroke]

    def revert(self, doc):
        for idx, stroke in reversed(self.removed):
            doc.strokes.insert(min(idx, len(doc.strokes)), stroke)


class MoveStrokes(Command):
    label = "Move"

    def __init__(self, ids: list[int], delta):
        self.ids = set(ids)
        self.delta = np.asarray(delta, np.float32)

    def apply(self, doc):
        doc.translate_ids(self.ids, self.delta, touch=False)

    def revert(self, doc):
        doc.translate_ids(self.ids, -self.delta, touch=False)


class Batch(Command):
    """Several commands that undo/redo as one step (e.g. 'replace handwriting with text')."""

    def __init__(self, commands: list[Command], label: str = "Edit"):
        self.commands = list(commands)
        self.label = label

    def apply(self, doc):
        for c in self.commands:
            c.apply(doc)

    def revert(self, doc):
        for c in reversed(self.commands):
            c.revert(doc)


class ClearAll(Command):
    label = "Clear"

    def __init__(self, strokes: list[Stroke]):
        self.snapshot = list(strokes)

    def apply(self, doc):
        doc.strokes = []

    def revert(self, doc):
        doc.strokes = list(self.snapshot)


class Document:
    MAX_HISTORY = 200

    def __init__(self) -> None:
        self.strokes: list[Stroke] = []
        self.version = 0
        self._undo: list[Command] = []
        self._redo: list[Command] = []
        self._groups = itertools.count(1)

    def touch(self) -> None:
        self.version += 1

    def new_group(self) -> int:
        return next(self._groups)

    def execute(self, cmd: Command, already_applied: bool = False) -> None:
        if not already_applied:
            cmd.apply(self)
        self._undo.append(cmd)
        del self._undo[:-self.MAX_HISTORY]
        self._redo.clear()
        self.touch()

    def undo(self) -> Command | None:
        if not self._undo:
            return None
        cmd = self._undo.pop()
        cmd.revert(self)
        self._redo.append(cmd)
        self.touch()
        return cmd

    def redo(self) -> Command | None:
        if not self._redo:
            return None
        cmd = self._redo.pop()
        cmd.apply(self)
        self._undo.append(cmd)
        self.touch()
        return cmd

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # ---- live edits (recorded as a command once the gesture ends) ----
    def remove_live(self, stroke: Stroke) -> tuple[int, Stroke]:
        idx = next(i for i, s in enumerate(self.strokes) if s is stroke)
        self.strokes.pop(idx)
        self.touch()
        return idx, stroke

    def translate_ids(self, ids, delta, touch: bool = True) -> None:
        ids = set(ids)
        for s in self.strokes:
            if s.id in ids:
                s.translate(delta)
        if touch:
            self.touch()

    # ---- queries ----
    def hit_test(self, p, radius: float) -> Stroke | None:
        for s in reversed(self.strokes):
            x0, y0, x1, y1 = s.bounds()
            if p[0] < x0 - radius or p[0] > x1 + radius or p[1] < y0 - radius or p[1] > y1 + radius:
                continue
            if s.distance_to(p) <= radius:
                return s
        return None

    def group_ids(self, group: int) -> list[int]:
        return [s.id for s in self.strokes if s.group == group]

    def strokes_with_ids(self, ids) -> list[Stroke]:
        ids = set(ids)
        return [s for s in self.strokes if s.id in ids]

    def bounds(self) -> tuple[float, float, float, float] | None:
        if not self.strokes:
            return None
        b = np.array([s.bounds() for s in self.strokes])
        return float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())
