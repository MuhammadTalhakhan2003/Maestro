"""Render a scripted demo video of Maestro (no camera needed).

    python tools/make_demo_video.py                 # -> exports/maestro_demo.mp4
    python tools/make_demo_video.py --out demo.mp4

The real app runs frame by frame, driven by synthetic hands that follow a choreographed
script. A translucent "ghost hand" and chapter captions are drawn on top so viewers can
see which gesture triggers what. Encoded as H.264 (needs: pip install imageio-ffmpeg).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maestro.app import MaestroApp  # noqa: E402
from maestro.config import Settings, Theme  # noqa: E402
from maestro.document import ClearAll  # noqa: E402
from maestro.handwriting import MODEL_PATH  # noqa: E402
from maestro.symbols import TEMPLATES  # noqa: E402
from maestro.tracker import FINGER_TIPS, HAND_CONNECTIONS, Hand  # noqa: E402
from maestro.ui import TextRenderer, ease_out, fade_region, glass_panel  # noqa: E402

FPS = 30
W, H = 1280, 720
HAND_SCALE = 0.62
ALL4 = ("index", "middle", "ring", "pinky")


# ------------------------------------------------------------------ synthetic hands
CHAINS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
KNUCKLES = {"index": (-42, -100), "middle": (-14, -104), "ring": (13, -101), "pinky": (37, -94)}
LENGTHS = {"index": (38, 26, 22), "middle": (42, 28, 24), "ring": (39, 26, 22), "pinky": (30, 20, 18)}


def _pose(extended, pinch: bool) -> np.ndarray:
    """A natural-looking right hand, palm towards the camera, wrist at the origin.
    Curled fingers fold towards the camera, so in 2-D they are short stubs above the knuckles."""
    pts = np.zeros((21, 2), np.float32)
    for name, (mcp, pip, dip, tip) in CHAINS.items():
        base = np.array(KNUCKLES[name], np.float32)
        a, b, c = LENGTHS[name]
        spread = {"index": -0.10, "middle": -0.02, "ring": 0.06, "pinky": 0.16}[name]
        d = np.array([math.sin(spread), -math.cos(spread)], np.float32)
        pts[mcp] = base
        if name in extended or (pinch and name == "index"):
            pts[pip], pts[dip], pts[tip] = base + d * a, base + d * (a + b), base + d * (a + b + c)
        else:
            pts[pip], pts[dip], pts[tip] = base + d * 24, base + d * 18 + (2, 0), base + d * 6 + (3, 0)
    if pinch:
        tip = pts[8]
        pts[1], pts[2], pts[3] = (-34, -22), (-58, -48), tip + (-12, 24)
        pts[4] = tip + (0, 4)
    elif "thumb" in extended:
        pts[1], pts[2], pts[3], pts[4] = (-34, -22), (-60, -44), (-78, -62), (-92, -78)
    else:
        pts[1], pts[2], pts[3], pts[4] = (-30, -22), (-44, -42), (-38, -58), (-22, -64)
    return pts


def hand(kind: str, at, label: str = "Right") -> Hand:
    at = np.asarray(at, np.float32)
    fingers = {"draw": ("index",), "hover": ("index", "middle"), "palm": ALL4 + ("thumb",),
               "fist": (), "pinch": ()}[kind]
    pts = _pose(fingers, kind == "pinch") * HAND_SCALE
    if label == "Left":
        pts[:, 0] = -pts[:, 0]
    anchor = (pts[4] + pts[8]) / 2 if kind == "pinch" else pts[8]
    return Hand(label, 0.99, pts + (at - anchor), np.zeros(21, np.float32))


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class FakeTracker:
    latency_ms = 0.0

    def __init__(self):
        self.hands: list[Hand] = []

    def process(self, frame, ts):
        return list(self.hands)

    def close(self):
        pass


class Encoder:
    """Pipe raw frames into ffmpeg (H.264, yuv420p, faststart) for maximum compatibility."""

    def __init__(self, path: Path):
        import imageio_ffmpeg
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()


# ------------------------------------------------------------------ the director
class Director:
    def __init__(self, out: Path, tmp: Path):
        self.tracker = FakeTracker()
        settings = Settings(show_pip=False, export_dir=tmp / "exports", slides_dir=ROOT / "slides")
        self.app = MaestroApp(settings, capture=object(), tracker=self.tracker)
        self.app.rng = np.random.default_rng(7)
        self.app.particles.rng = np.random.default_rng(7)
        self.t = self.app.t0
        self.frame = np.zeros((H, W, 3), np.uint8)
        self.enc = Encoder(out)
        self.text = TextRenderer()
        self.pos = np.array([760.0, 820.0])   # off-screen, below
        self.kind = "hover"
        self.caption: tuple | None = None
        self.frames = 0

    # ---- low level
    def tick(self, *hands: Hand, n: int = 1) -> None:
        for _ in range(n):
            self.tracker.hands = list(hands)
            self.t += 1 / FPS
            out = self.app.step(self.frame, self.t, mirror=False)
            for h in hands:
                draw_ghost(out, h)
            self._draw_caption(out)
            self.enc.write(out)
            self.frames += 1

    def idle(self, secs: float) -> None:
        self.tick(n=int(secs * FPS))

    def hold(self, secs: float, kind: str | None = None) -> None:
        kind = kind or self.kind
        self.kind = kind
        self.tick(hand(kind, self.pos), n=max(1, int(secs * FPS)))

    def move(self, to, secs: float = 0.6, kind: str = "hover") -> None:
        start, to = self.pos.copy(), np.asarray(to, float)
        n = max(2, int(secs * FPS))
        for k in range(1, n + 1):
            self.pos = start + (to - start) * smoothstep(k / n)
            self.tick(hand(kind, self.pos))
        self.kind = kind

    def stroke(self, points, speed: float = 9.0, hold: float = 0.0, approach: float = 0.5) -> None:
        """Hover to the start, draw along points at `speed` px/frame, optionally hold, lift."""
        pts = np.asarray(points, np.float32)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        n = max(2, int(seg.sum() / speed))
        cum = np.concatenate([[0], np.cumsum(seg)])
        s = np.linspace(0, cum[-1], n)
        path = np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], 1)
        self.move(path[0], approach)
        self.hold(0.12, "hover")
        for p in path:
            self.pos = p
            self.tick(hand("draw", p))
        if hold:
            self.hold(hold, "draw")
        self.hold(0.25, "hover")

    def pinch_drag(self, start, end, secs: float = 1.0) -> None:
        self.move(start, 0.5)
        self.hold(0.15, "hover")
        self.hold(0.25, "pinch")
        start, end = np.asarray(start, float), np.asarray(end, float)
        n = int(secs * FPS)
        for k in range(1, n + 1):
            self.pos = start + (end - start) * smoothstep(k / n)
            self.tick(hand("pinch", self.pos))
        self.hold(0.2, "pinch")
        self.hold(0.3, "hover")

    def clear(self) -> None:
        doc = self.app.doc
        if doc.strokes:
            doc.execute(ClearAll(doc.strokes))

    # ---- captions
    def chapter(self, number: str, title: str, subtitle: str, secs: float) -> None:
        self.caption = (number, title, subtitle, self.t, self.t + secs)

    def _draw_caption(self, out: np.ndarray) -> None:
        if self.caption is None:
            return
        number, title, subtitle, t0, t1 = self.caption
        if self.t > t1:
            self.caption = None
            return
        a = min(ease_out((self.t - t0) / 0.35), 1.0, max(0.0, (t1 - self.t) / 0.35))
        T = self.text
        tw = max(T.measure(title, 22, "semibold")[0], T.measure(subtitle, 13)[0])
        w, h = tw + 96, 74
        x, y = 20, 84 + int((1 - a) * 8)

        def draw(img):
            glass_panel(img, x, y, w, h, r=18, opacity=0.7)
            T.draw(img, number, (x + 22, y + h // 2), 22, Theme.ACCENT, "light", anchor="lm")
            cv2.line(img, (x + 62, y + 18), (x + 62, y + h - 18), Theme.TEXT_DIM, 1, cv2.LINE_AA)
            T.draw(img, title, (x + 76, y + 27), 22, Theme.TEXT, "semibold", anchor="lm")
            T.draw(img, subtitle, (x + 76, y + 52), 13, Theme.TEXT_DIM, anchor="lm")

        fade_region(out, (x - 2, y - 2, w + 4, h + 4), a, draw)

    # ---- outro
    def outro(self, secs: float = 4.0) -> None:
        base = self.app._bg_base
        last = None
        n = int(secs * FPS)
        for k in range(n):
            self.t += 1 / FPS
            if last is None:
                last = self.app.step(self.frame, self.t, mirror=False)
            f = smoothstep(k / (0.8 * FPS))
            img = cv2.addWeighted(last, 1 - f, base, f, 0)
            a = smoothstep((k - 0.5 * FPS) / (0.8 * FPS))
            T = self.text
            T.draw(img, "MAESTRO", (W // 2, H // 2 - 40), 64, Theme.TEXT, "light", anchor="cm", alpha=a, tracking=22)
            ln = int(260 * smoothstep((k - 0.9 * FPS) / (0.7 * FPS)))
            if ln > 0:
                cv2.line(img, (W // 2 - ln // 2, H // 2 + 8), (W // 2 + ln // 2, H // 2 + 8), Theme.ACCENT, 1, cv2.LINE_AA)
            T.draw(img, "Conduct your canvas", (W // 2, H // 2 + 40), 20, Theme.TEXT_DIM, anchor="cm",
                   alpha=smoothstep((k - 1.1 * FPS) / (0.6 * FPS)))
            T.draw(img, "Python  ·  OpenCV  ·  MediaPipe  ·  PyTorch", (W // 2, H // 2 + 110), 14,
                   Theme.ACCENT, "semibold", anchor="cm", alpha=smoothstep((k - 1.5 * FPS) / (0.6 * FPS)),
                   tracking=1.5)
            self.enc.write(img)
            self.frames += 1


def draw_ghost(img: np.ndarray, h: Hand) -> None:
    """Translucent hand skeleton so viewers can see the gesture."""
    pts = h.pts
    x0, y0 = np.maximum(pts.min(axis=0) - 12, 0).astype(int)
    x1, y1 = np.minimum(pts.max(axis=0) + 12, [W, H]).astype(int)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    layer = roi.copy()
    p = np.round((pts - (x0, y0)) * 16).astype(int)
    for a, b in HAND_CONNECTIONS:  # dark outline keeps the hand visible on bright slides
        cv2.line(layer, tuple(p[a]), tuple(p[b]), (40, 36, 32), 6, cv2.LINE_AA, 4)
    for i in range(21):
        cv2.circle(layer, tuple(p[i]), (7 if i in FINGER_TIPS else 5) * 16, (40, 36, 32), -1, cv2.LINE_AA, 4)
    for a, b in HAND_CONNECTIONS:
        cv2.line(layer, tuple(p[a]), tuple(p[b]), (240, 240, 248), 3, cv2.LINE_AA, 4)
    for i in range(21):
        tip = i in FINGER_TIPS
        cv2.circle(layer, tuple(p[i]), (5 if tip else 3) * 16, Theme.ACCENT if tip else (240, 240, 248), -1,
                   cv2.LINE_AA, 4)
    roi[:] = cv2.addWeighted(layer, 0.55, roi, 0.45, 0)


# ------------------------------------------------------------------ choreography
def wobbly(points, amp=3.0, seed=0):
    rng = np.random.default_rng(seed)
    p = np.asarray(points, np.float32)
    n = len(p)
    noise = np.cumsum(rng.normal(0, 0.6, (n, 2)), axis=0)
    noise -= np.linspace(noise[0], noise[-1], n)
    return p + noise * amp / max(np.abs(noise).max(), 1e-6)


def circle(cx, cy, r, turns=1.0, n=90, start=-math.pi / 2):
    t = np.linspace(start, start + 2 * math.pi * turns, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


def template(name, cx, cy, size):
    p = dict(TEMPLATES)[name]
    p = (p - (p.min(0) + p.max(0)) / 2) / np.ptp(p, 0).max() * size
    return p + (cx, cy)


def menu_point(d: Director, index: int, count: int, radius: float = 118.0) -> np.ndarray:
    a = -math.pi / 2 + index * 2 * math.pi / count
    return d.app.menu.center + radius * np.array([math.cos(a), math.sin(a)])


def run(d: Director) -> None:
    app = d.app

    # Splash, then the "raise your hand" prompt.
    d.idle(3.6)
    d.move((760, 470), 0.9)
    d.hold(0.4)

    # 01 Drawing
    d.chapter("01", "Draw in the air", "Index finger draws  ·  One-Euro filter keeps it steady", 7.5)
    app.brush = "calligraphy"
    app.color_idx = 1
    t = np.linspace(0, 2 * math.pi, 140)
    d.stroke(np.stack([640 + 250 * np.sin(t), 330 + 95 * np.sin(2 * t)], 1), speed=11)
    app.brush = "rainbow"
    x = np.linspace(380, 900, 80)
    d.stroke(np.stack([x, 545 + 28 * np.sin((x - 380) / 45)], 1), speed=11)
    d.hold(0.8)
    d.clear()

    # 02 Shape perfection
    d.chapter("02", "Shapes perfect themselves", "Hold still at the end  ·  contour analysis does the rest", 10)
    app.brush, app.color_idx = "ink", 0
    d.stroke(wobbly(circle(330, 390, 105, turns=0.98), 5, 1), speed=10, hold=0.9)
    d.stroke(wobbly([(520, 300), (760, 304), (757, 470), (522, 466), (521, 306)], 4, 2), speed=10, hold=0.9)
    d.stroke(wobbly([(960, 300), (1090, 480), (840, 478), (958, 304)], 4, 3), speed=10, hold=0.9)
    d.hold(0.6)
    d.clear()

    # 03 Symbols
    d.chapter("03", "Doodles become icons", "$P point-cloud recognition  ·  heart, star, arrow, check ...", 9)
    app.color_idx = 2
    d.stroke(wobbly(template("Heart", 450, 390, 230), 5, 4), speed=10, hold=0.9)
    app.color_idx = 1
    d.stroke(wobbly(template("Star", 820, 390, 240), 4, 5), speed=11, hold=0.9)
    d.hold(0.5)

    # 04 Grab & move
    d.chapter("04", "Pinch to grab", "Strokes are vectors  ·  move anything, undo anything", 5)
    star = app.doc.strokes[-1].points
    grab = star[np.argmin(star[:, 0])]           # the star's left-most point
    d.pinch_drag(grab, grab + (150, 30), 1.2)
    d.hold(0.6)
    d.clear()

    # 05 Radial menu -> Neon brush, Kaleido symmetry
    d.chapter("05", "Radial menu", "Open palm  ·  point at a slice  ·  hold or pinch", 9)
    d.move((640, 430), 0.5)
    d.hold(0.75, "palm")
    brush = menu_point(d, 1, 10)
    d.move(brush, 0.45, "draw")
    d.hold(0.9, "draw")                           # dwell -> Brush submenu
    neon = menu_point(d, 1, 6, 112)
    d.move(neon + (6, 6), 0.3, "draw")
    d.hold(0.2, "draw")
    d.hold(0.3, "pinch")                          # pinch to confirm Neon
    d.hold(0.3, "hover")
    app.color_idx = 4
    d.move((640, 430), 0.4)
    d.hold(0.75, "palm")
    sym = menu_point(d, 3, 10)
    d.move(sym, 0.45, "draw")
    d.hold(0.9, "draw")                           # Symmetry submenu
    kaleido = menu_point(d, 3, 4, 112)
    d.move(kaleido, 0.35, "draw")
    d.hold(0.2, "draw")
    d.hold(0.3, "pinch")
    d.hold(0.4, "hover")

    # 06 Kaleidoscope
    d.chapter("06", "Kaleidoscope symmetry", "One stroke, sixteen reflections, rendered live", 7)
    s = np.linspace(0, 1, 60)
    d.stroke(np.stack([660 + 210 * s, 340 - 120 * s + 45 * np.sin(s * 9)], 1), speed=6)
    app.color_idx = 3
    d.stroke(np.stack([700 + 120 * np.cos(s * 3), 300 - 150 * s], 1), speed=6)
    d.hold(0.6)

    # 07 Zoom & rotate
    d.chapter("07", "Zoom & rotate", "Pinch with both hands, like a touchscreen", 6)
    d.move((900, 640), 0.4)
    a0, b0 = np.array([560.0, 380.0]), np.array([720.0, 380.0])
    for k in range(10):
        d.tick(hand("pinch", a0, "Left"), hand("pinch", b0, "Right"))
    n = 50
    for k in range(1, n + 1):
        f = smoothstep(k / n)
        ang = 0.35 * f
        spread = 80 + 190 * f
        c = np.array([640.0, 380.0])
        v = spread * np.array([math.cos(ang), math.sin(ang)])
        d.tick(hand("pinch", c - v, "Left"), hand("pinch", c + v, "Right"))
    for k in range(12):
        d.tick(hand("pinch", c - v, "Left"), hand("pinch", c + v, "Right"))
    d.pos = c + v
    d.hold(0.5, "hover")
    app._reset_view()
    d.hold(0.8, "hover")
    app.sym_idx = 0
    d.clear()

    # 08 Air writing + maths
    if app.recognizer.available:
        d.chapter("08", "Air writing & maths", "Our CNN, trained on 131,600 handwritten characters", 9.5)
        app.brush, app.color_idx = "write", 0
        app.toasts._items.clear()
        x, y, gap = 330, 300, 130
        d.stroke([(x, y), (x + 80, y), (x + 30, y + 135)], speed=7)                        # 7
        x += gap
        d.stroke([(x, y + 68), (x + 80, y + 68)], speed=7)                                 # +
        d.stroke([(x + 40, y + 28), (x + 40, y + 108)], speed=7)
        x += gap
        d.stroke([(x + 62, y + 135), (x + 62, y), (x, y + 90), (x + 86, y + 90)], speed=7)  # 4
        x += gap
        d.stroke([(x, y + 50), (x + 80, y + 50)], speed=7)                                 # =
        d.stroke([(x, y + 90), (x + 80, y + 90)], speed=7)
        d.move((900, 600), 0.6)
        d.hold(2.6, "hover")
        d.clear()

    # 09 Slides
    d.chapter("09", "Present with your hands", "Swipe to change slides  ·  two fingers for a laser", 11)
    app.brush, app.color_idx = "ink", 1
    app._set_scene(3)
    app.toasts._items.clear()
    d.hold(1.4, "hover")
    d.move((1000, 420), 0.4, "palm")
    for k in range(9):                                # quick sweep to the left -> next slide
        d.pos = np.array([1000 - k * 75.0, 420.0])
        d.tick(hand("palm", d.pos))
    d.hold(0.6, "hover")
    d.move((311, 400), 0.5)
    for k in range(70):                               # laser glides across the pipeline boxes
        d.pos = np.array([311 + k * 9.4, 400 + 10 * math.sin(k / 6)])
        d.tick(hand("hover", d.pos))
    d.hold(0.5)
    d.stroke(wobbly(circle(640, 384, 95, turns=0.98), 3, 9) * (1.0, 0.55) + (0, 384 * 0.45),
             speed=9, hold=0.9)
    d.hold(1.0, "hover")
    d.move((760, 830), 0.7)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "exports" / "maestro_demo.mp4")
    args = ap.parse_args()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = Director(args.out, Path(tmp))
        if not MODEL_PATH.exists():
            print("Note: handwriting model not found - the air-writing chapter will be skipped.")
        try:
            run(d)
            d.outro()
        finally:
            d.enc.close()
    print(f"{args.out}  ({d.frames / FPS:.1f} s, {d.frames} frames)")


if __name__ == "__main__":
    main()
