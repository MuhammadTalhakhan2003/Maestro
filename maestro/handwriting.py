"""Air-writing recognition.

Pipeline:
  1. group strokes into glyphs (strokes whose horizontal extents overlap form one character)
  2. operators (+ - x / =) are recognised geometrically from straight strokes
  3. other glyphs are rasterised EMNIST-style (28x28, centred, thick blurred ink) and
     classified by our CNN (trained on EMNIST-Balanced, run through OpenCV DNN)
  4. word-level context picks letters vs digits (resolves O/0, S/5, I/1, Z/2 ...)
  5. "12 + 7 =" style expressions are evaluated by a tiny safe arithmetic parser
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import MODELS_DIR
from .geometry import path_length

MODEL_PATH = MODELS_DIR / "emnist_cnn.onnx"
LABELS_PATH = MODELS_DIR / "emnist_labels.json"
OPERATORS = "+-×/="


# ------------------------------------------------------------------ rasterisation
def rasterize_glyph(strokes: list[np.ndarray], size: int = 28) -> np.ndarray:
    """Render strokes the way EMNIST glyphs look: the long side spans ~23/28 px, the centre
    of mass sits near the middle, strokes are ~3.8 px thick with soft edges."""
    k = 4
    big = size * k
    pts_all = np.vstack([np.asarray(s, np.float32).reshape(-1, 2) for s in strokes])
    x0, y0 = pts_all.min(axis=0)
    x1, y1 = pts_all.max(axis=0)
    side = max(x1 - x0, y1 - y0, 1e-3)
    scale = (23.0 * k - 3.8 * k) / side
    canvas = np.zeros((big, big), np.uint8)
    off = np.array([big / 2, big / 2]) - np.array([(x0 + x1) / 2, (y0 + y1) / 2]) * scale
    thick = int(round(3.8 * k))
    for s in strokes:
        p = np.round((np.asarray(s, np.float32).reshape(-1, 2) * scale + off) * 16).astype(np.int32)
        if len(p) == 1:
            cv2.circle(canvas, tuple(p[0]), thick * 8, 255, -1, cv2.LINE_AA, 4)
        else:
            cv2.polylines(canvas, [p.reshape(-1, 1, 2)], False, 255, thick, cv2.LINE_AA, 4)
    # shift centre of mass to the middle (EMNIST mean is ~13.5 px)
    m = cv2.moments(canvas, binaryImage=False)
    if m["m00"] > 0:
        dx, dy = big / 2 - m["m10"] / m["m00"], big / 2 - m["m01"] / m["m00"]
        dx, dy = float(np.clip(dx, -2 * k, 2 * k)), float(np.clip(dy, -2 * k, 2 * k))
        canvas = cv2.warpAffine(canvas, np.float32([[1, 0, dx], [0, 1, dy]]), (big, big))
    canvas = cv2.GaussianBlur(canvas, (0, 0), k * 0.7)
    small = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return small / max(float(small.max()), 1e-6)


# ------------------------------------------------------------------ grouping
@dataclass
class Glyph:
    strokes: list[np.ndarray]
    box: tuple[float, float, float, float]  # x0, y0, x1, y1

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2


def _box(strokes) -> tuple[float, float, float, float]:
    p = np.vstack([np.asarray(s).reshape(-1, 2) for s in strokes])
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def group_glyphs(strokes: list[np.ndarray]) -> list[Glyph]:
    """Union strokes whose x-ranges overlap by more than 40% of the narrower one."""
    items = [(s, _box([s])) for s in strokes if len(s)]
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            # Pad so a perfectly vertical stroke (zero width) can still overlap, e.g. in "+".
            pad = max(2.0, 0.04 * max(a[3] - a[1], b[3] - b[1]))
            overlap = min(a[2], b[2]) - max(a[0], b[0]) + 2 * pad
            narrow = min(a[2] - a[0], b[2] - b[0]) + 2 * pad
            if overlap > 0.4 * narrow:
                parent[find(i)] = find(j)
    groups: dict[int, list[np.ndarray]] = {}
    for i, (s, _) in enumerate(items):
        groups.setdefault(find(i), []).append(s)
    glyphs = [Glyph(g, _box(g)) for g in groups.values()]
    return sorted(glyphs, key=lambda g: g.cx)


def line_height(glyphs: list[Glyph]) -> float:
    hs = np.array([g.height for g in glyphs])
    if len(hs) == 0:
        return 1.0
    tall = hs[hs >= 0.45 * hs.max()]
    return float(np.median(tall)) if len(tall) else float(hs.max())


# ------------------------------------------------------------------ operators
def _straight(stroke: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """(angle_deg in [0,180) with y up, length, start, end) if the stroke is a straight line."""
    s = np.asarray(stroke, np.float32).reshape(-1, 2)
    if len(s) < 2:
        return None
    a, b = s[0], s[-1]
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-3 or path_length(s) > 1.35 * length:
        return None
    dev = np.abs(d[0] * (s[:, 1] - a[1]) - d[1] * (s[:, 0] - a[0])) / length
    if dev.max() > 0.14 * length:
        return None
    ang = math.degrees(math.atan2(-d[1], d[0])) % 180.0
    return ang, length, a, b


def _horizontal(ang: float, tol: float = 22) -> bool:
    return ang < tol or ang > 180 - tol


def _segments_cross(a0, a1, b0, b1, lo=0.15, hi=0.85) -> bool:
    """True if the segments intersect away from their ends."""
    r, s = a1 - a0, b1 - b0
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return False
    q = b0 - a0
    t = (q[0] * s[1] - q[1] * s[0]) / den
    u = (q[0] * r[1] - q[1] * r[0]) / den
    return lo <= t <= hi and lo <= u <= hi


def detect_operator(glyph: Glyph, lh: float) -> str | None:
    lines = [_straight(s) for s in glyph.strokes]
    if not lines or any(x is None for x in lines):
        return None
    if len(lines) == 1:
        ang, length, _, _ = lines[0]
        if _horizontal(ang) and length > 0.3 * lh and glyph.height < 0.45 * length:
            return "-"
        if 28 <= ang <= 64 and length > 0.5 * lh:
            return "/"
        return None
    if len(lines) == 2:
        (a1, l1, s1, e1), (a2, l2, s2, e2) = lines
        if _horizontal(a1) and _horizontal(a2):
            gap = abs((s1[1] + e1[1]) / 2 - (s2[1] + e2[1]) / 2)
            if gap > 0.12 * max(l1, l2) and min(l1, l2) > 0.45 * max(l1, l2):
                return "="
            return None
        horiz = [_horizontal(a1), _horizontal(a2)]
        vert = [abs(a1 - 90) < 25, abs(a2 - 90) < 25]
        if (horiz[0] and vert[1]) or (horiz[1] and vert[0]):
            if _segments_cross(s1, e1, s2, e2, 0.2, 0.8):
                return "+"
        diag = sorted([a1, a2])
        if 20 <= diag[0] <= 70 and 110 <= diag[1] <= 160 and _segments_cross(s1, e1, s2, e2, 0.2, 0.8):
            return "×"
    return None


# ------------------------------------------------------------------ recognition
@dataclass
class Reading:
    text: str                  # what to display
    expression: str | None     # the arithmetic expression, if this was maths
    result: str | None         # its evaluated value, if it ended with "="
    confidence: float


class HandwritingRecognizer:
    def __init__(self, model_path: Path = MODEL_PATH, labels_path: Path = LABELS_PATH):
        self.net = None
        self.labels: list[str] = []
        if Path(model_path).exists() and Path(labels_path).exists():
            self.net = cv2.dnn.readNetFromONNX(str(model_path))
            self.labels = json.loads(Path(labels_path).read_text())
        upper = [lab.upper() for lab in self.labels]
        self._digit_idx = np.array([i for i, lab in enumerate(self.labels) if lab.isdigit()])
        self._letter_idx = np.array([i for i, lab in enumerate(self.labels) if lab.isalpha()])
        self._upper = upper

    @property
    def available(self) -> bool:
        return self.net is not None

    def probabilities(self, glyphs: list[Glyph]) -> np.ndarray:
        batch = np.stack([rasterize_glyph(g.strokes) for g in glyphs])[:, None]
        self.net.setInput(batch.astype(np.float32))
        logits = self.net.forward()
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def read(self, strokes: list[np.ndarray]) -> Reading | None:
        if not self.available or not strokes:
            return None
        glyphs = group_glyphs(strokes)
        if not glyphs:
            return None
        lh = line_height(glyphs)
        ops = [detect_operator(g, lh) for g in glyphs]
        others = [g for g, op in zip(glyphs, ops) if op is None]
        probs = self.probabilities(others) if others else np.zeros((0, len(self.labels)))

        digit_mass = probs[:, self._digit_idx].sum(axis=1) if len(probs) else np.zeros(0)
        is_math = any(op is not None for op in ops) and len(probs) > 0 and float(np.mean(digit_mass)) > 0.4

        chars: list[str] = []
        confs: list[float] = []
        k = 0
        for g, op in zip(glyphs, ops):
            if op is not None and (is_math or op in "-=+/"):
                chars.append(op)
                confs.append(1.0)
                continue
            if op is not None:  # "×" in prose is the letter X
                chars.append("X")
                confs.append(0.8)
                continue
            p = probs[k]
            k += 1
            if is_math:
                pool = self._digit_idx
            else:
                pool = self._digit_idx if float(np.mean(digit_mass)) > 0.5 else self._letter_idx
            best = pool[int(np.argmax(p[pool]))]
            chars.append(self._upper[best])
            confs.append(float(p[best] / max(p[pool].sum(), 1e-9)))

        if is_math:
            expr = "".join(chars)
            body = expr[:-1] if expr.endswith("=") else expr
            result = evaluate(body) if expr.endswith("=") else None
            pretty = re.sub(r"\s*([+\-×/=])\s*", r" \1 ", expr).strip()
            return Reading(pretty, body, result, float(np.mean(confs)))

        # prose: insert spaces at wide gaps
        text = chars[0]
        for prev, g, ch in zip(glyphs, glyphs[1:], chars[1:]):
            if g.box[0] - prev.box[2] > 0.55 * lh:
                text += " "
            text += ch
        return Reading(text, None, None, float(np.mean(confs)))


# ------------------------------------------------------------------ arithmetic
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[+\-×/]")


def evaluate(expr: str) -> str | None:
    """Evaluate + - × / with precedence. Returns a formatted number or None if malformed."""
    tokens = _TOKEN.findall(expr.replace(" ", ""))
    if not tokens or "".join(tokens) != expr.replace(" ", ""):
        return None
    pos = 0

    def number():
        nonlocal pos
        sign = 1.0
        while pos < len(tokens) and tokens[pos] in "+-":
            sign = -sign if tokens[pos] == "-" else sign
            pos += 1
        if pos >= len(tokens) or not tokens[pos][0].isdigit():
            raise ValueError
        v = float(tokens[pos])
        pos += 1
        return sign * v

    def term():
        nonlocal pos
        v = number()
        while pos < len(tokens) and tokens[pos] in "×/":
            op = tokens[pos]
            pos += 1
            rhs = number()
            if op == "/" and rhs == 0:
                raise ZeroDivisionError
            v = v * rhs if op == "×" else v / rhs
        return v

    try:
        v = term()
        while pos < len(tokens):
            op = tokens[pos]
            pos += 1
            rhs = term()
            v = v + rhs if op == "+" else v - rhs
    except ZeroDivisionError:
        return "undefined"
    except (ValueError, IndexError):
        return None
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")
