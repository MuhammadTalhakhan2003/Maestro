"""Maestro application: camera loop, gesture -> action state machine, and rendering."""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import partial

import cv2
import numpy as np

from .config import BRUSH_LABELS, BRUSHES, PALETTE, SCENES, SIZES, SYMMETRY, Settings, Theme
from .document import AddStrokes, Batch, ClearAll, Document, MoveStrokes, RemoveStrokes, Stroke
from .effects import Particles
from .exporter import export_document
from .geometry import View, chaikin, symmetric_copies
from .gestures import Gesture, GestureEngine, HandReading, SwipeDetector, pinch_ratio
from .handwriting import HandwritingRecognizer, Reading, group_glyphs, line_height
from .pipeline import CaptureWorker
from .radial_menu import MenuItem, RadialMenu
from .recorder import Recorder
from .render import (LiveCanvas, composite, draw_dot_grid, hue_color, make_text_stroke, render_strokes,
                     studio_background, warp_layers)
from .shapes import recognize
from .slides import SlideDeck
from .symbols import match_symbol
from .tracker import FINGER_TIPS, HAND_CONNECTIONS, HandTracker, PersonSegmenter
from .ui import (TextRenderer, Toasts, draw_arc, ease_out, glass_panel, mix, paste_rounded, pill,
                 rounded_rect_masks, solid_like)

WINDOW = "Maestro"


class Mode(str, Enum):
    READY = "Ready"
    DRAW = "Drawing"
    ERASE = "Erasing"
    GRAB = "Moving"
    PAN = "Panning"
    TRANSFORM = "Transform"
    MENU = "Menu"
    HOVER = "Hover"
    LASER = "Laser"
    PAUSED = "Paused"
    CHARGING = "Opening menu"
    AWAY = "No hands"


HINTS = {
    Mode.MENU: "Point at a slice  ·  hold to choose  ·  pinch to confirm  ·  fist to close",
    Mode.DRAW: "Hold still at the end of a stroke to perfect the shape or symbol",
    Mode.GRAB: "Release the pinch to drop",
    Mode.TRANSFORM: "Spread to zoom  ·  twist to rotate  ·  move to pan",
    Mode.ERASE: "Sweep across strokes to erase them",
    Mode.LASER: "Laser pointer  ·  swipe with an open hand to change slides",
}
DEFAULT_HINT = ("Index — draw  ·  Two fingers — hover  ·  Open palm — menu  ·  "
                "Pinch — move / pan  ·  Both hands pinch — zoom  ·  H — help")
WRITE_HINT = "Write in capitals  ·  pause to convert  ·  end a sum with = to solve it"
SLIDES_HINT = "Swipe with an open hand — next / previous  ·  Two fingers — laser  ·  Index — annotate"


@dataclass
class ActiveStroke:
    group: int
    color: tuple[int, int, int]
    brush: str
    seed: float
    sym_center: np.ndarray
    sym: tuple[int, bool]
    baseline_palm: float
    points: list = field(default_factory=list)
    widths: list = field(default_factory=list)
    length: float = 0.0
    last_screen: np.ndarray | None = None
    last_t: float = 0.0
    width_ema: float = 0.0
    anchor: np.ndarray | None = None
    anchor_t: float = 0.0
    snap_tried: bool = False
    snapped: str | None = None

    def as_strokes(self, smooth: bool = True) -> list[Stroke]:
        pts = np.array(self.points, np.float32).reshape(-1, 2)
        w = np.array(self.widths, np.float32)
        if smooth and not self.snapped:
            pts, w = chaikin(pts, w, 2)
        return [Stroke(p, w.copy(), self.color, self.brush, self.group, shape=self.snapped, seed=self.seed)
                for p in symmetric_copies(pts, self.sym_center, *self.sym)]


@dataclass
class WriteSession:
    """Strokes written with the Air Write tool that are waiting to be recognised."""
    ids: list[int] = field(default_factory=list)
    last_t: float = 0.0
    reading: Reading | None = None


class MaestroApp:
    SCENES = SCENES
    MENU_HOLD = 0.5      # seconds of open palm to summon the menu
    SNAP_HOLD = 0.55     # seconds of stillness to perfect a shape
    LOST_GRACE = 0.15    # tolerate brief tracking dropouts mid-stroke
    WRITE_IDLE = 1.3     # seconds after the last written stroke before converting to text

    def __init__(self, settings: Settings, capture=None, tracker=None, segmenter=None):
        self.settings = settings
        self.size = (settings.height, settings.width)
        live = capture is None
        self.cap = capture if capture is not None else self._open_camera()
        self.tracker = tracker if tracker is not None else HandTracker(
            settings.model_path, num_hands=2, detect_width=settings.detect_width)
        self.segmenter = segmenter
        if self.segmenter is None and live and settings.segmenter_path.exists():
            self.segmenter = PersonSegmenter(settings.segmenter_path)
        self.recognizer = HandwritingRecognizer()
        self.gestures = GestureEngine()
        self.swipe = SwipeDetector()
        self.doc = Document()
        self.main_doc = self.doc
        self.slide_docs: dict[int, Document] = {}
        self.deck = SlideDeck(settings.slides_dir, self.size)
        self.slide_idx = 0
        self.view = View()
        self.text = TextRenderer()
        self.toasts = Toasts()
        self.particles = Particles()
        self.recorder = Recorder()
        self.rng = np.random.default_rng()

        self.color_idx = 0
        self.brush = "ink"
        self.size_idx = 1
        self.sym_idx = 0
        self.scene = 0
        self.ink_behind = False
        self.show_pip = settings.show_pip
        self.show_help = False
        self.debug = False
        self.fullscreen = False

        self.sym_center = self._screen_center_world()
        self.menu = RadialMenu(self._build_menu())
        self.mode = Mode.AWAY
        self.active: ActiveStroke | None = None
        self.write = WriteSession()
        self._erased: list | None = None
        self._drag: dict | None = None
        self._pair_prev: tuple[np.ndarray, np.ndarray] | None = None
        self._palm_since: float | None = None
        self._palm_prev: tuple[float, np.ndarray] | None = None
        self._suppress = False
        self._last_primary_t = -10.0
        self._readings: list[HandReading] = []
        self._primary: HandReading | None = None
        self._laser: list[tuple[float, np.ndarray]] = []
        self._t = time.perf_counter()

        h, w = self.size
        self._bg_base = studio_background(w, h)
        self._bg_key = None
        self._bg = None
        self._layers = None
        self._layers_key = None
        self._layers_M = np.eye(3)
        self._grab_static = None
        self._canvas_key = None
        self._canvas_cache = None
        self._slide_key = None
        self._slide_bg = None
        self._mask_raw: np.ndarray | None = None
        self._mask_smooth: np.ndarray | None = None
        self.live = LiveCanvas(self.size)
        self._last_frame: np.ndarray | None = None
        self._worker: CaptureWorker | None = None
        self.fps = 0.0
        self.t0 = time.perf_counter()

    # ------------------------------------------------------------------ setup
    def _open_camera(self):
        # On Windows, Media Foundation delivers full frame rate on many webcams where
        # DirectShow is capped at 15 fps; DirectShow stays as a fallback.
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        cap = None
        for backend in backends:
            cap = cv2.VideoCapture(self.settings.camera, backend)
            if cap.isOpened():
                break
            cap.release()
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(self.settings.camera)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {self.settings.camera}. "
                               "Close other apps using it or try --camera 1.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def _build_menu(self) -> list[MenuItem]:
        colors = MenuItem("Color", detail=lambda: PALETTE[self.color_idx][0], children=[
            MenuItem(name, partial(self._set_color, i), swatch=c,
                     is_active=partial(lambda i: self.color_idx == i, i))
            for i, (name, c) in enumerate(PALETTE)])
        brushes = MenuItem("Brush", detail=lambda: BRUSH_LABELS[self.brush], children=[
            MenuItem(BRUSH_LABELS[b], partial(self._set_brush, b),
                     is_active=partial(lambda b: self.brush == b, b))
            for b in BRUSHES])
        sizes = MenuItem("Size", detail=lambda: SIZES[self.size_idx][0], children=[
            MenuItem(label, partial(self._set_size, i),
                     is_active=partial(lambda i: self.size_idx == i, i))
            for i, (label, _) in enumerate(SIZES)])
        symmetry = MenuItem("Symmetry", detail=lambda: SYMMETRY[self.sym_idx][0], children=[
            MenuItem(label, partial(self._set_symmetry, i),
                     is_active=partial(lambda i: self.sym_idx == i, i))
            for i, (label, _, _) in enumerate(SYMMETRY)])
        scene = MenuItem("Scene", detail=lambda: self.scene_name, children=[
            MenuItem(name, partial(self._set_scene, i), is_active=partial(lambda i: self.scene == i, i))
            for i, name in enumerate(SCENES)] + [
            MenuItem("Depth", self._toggle_depth, keep_open=True,
                     detail=lambda: "Ink behind" if self.ink_behind else "Ink in front"),
            MenuItem("Reset view", self._reset_view),
        ])
        return [
            colors, brushes, sizes, symmetry,
            MenuItem("Undo", self._undo, keep_open=True),
            MenuItem("Redo", self._redo, keep_open=True),
            scene,
            MenuItem("Record", self._toggle_record, detail=self._record_label),
            MenuItem("Save", self._save),
            MenuItem("Clear", self._clear),
        ]

    # ------------------------------------------------------------- properties
    @property
    def now(self) -> float:
        return self._t

    @property
    def scene_name(self) -> str:
        return SCENES[self.scene]

    @property
    def color(self) -> tuple[int, int, int]:
        return PALETTE[self.color_idx][1]

    @property
    def base_width(self) -> float:
        return float(SIZES[self.size_idx][1])

    @property
    def sym(self) -> tuple[int, bool]:
        _, n, mirror = SYMMETRY[self.sym_idx]
        return n, mirror

    def _screen_center(self) -> np.ndarray:
        h, w = self.size
        return np.array([w / 2, h / 2], np.float32)

    def _screen_center_world(self) -> np.ndarray:
        return self.view.to_world(self._screen_center())[0]

    def _toast(self, text: str) -> None:
        self.toasts.show(text, self.now)

    # -------------------------------------------------------------- main loop
    def run(self) -> None:
        h, w = self.size
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, w, h)
        self._worker = CaptureWorker(self.cap, self.tracker, self.size, self.t0, segmenter=self.segmenter).start()
        seq = 0
        try:
            while True:
                self._worker.want_mask = self.scene_name == "Presenter"
                item = self._worker.get(seq)
                if self._worker.error is not None:
                    raise self._worker.error
                if item is not None:
                    seq, frame, hands, t, mask = item
                    out = self.step(frame, t, mirror=False, hands=hands, mask=mask)
                    self.recorder.write(out, t)
                    cv2.imshow(WINDOW, out)
                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self.on_key(key):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.close()

    def step(self, frame: np.ndarray, now: float, mirror: bool = True, hands=None,
             mask: np.ndarray | None = None) -> np.ndarray:
        """Process one frame. If `hands` is None the tracker runs here (tests / simple use);
        the live app passes hands (and the person mask) from the background worker."""
        h, w = self.size
        if mirror:
            frame = cv2.flip(frame, 1)
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        dt = max(now - getattr(self, "_prev_t", now - 1 / 30), 1e-3)
        self._prev_t = now
        self._t = now
        self.fps = 1 / dt if self.fps == 0 else self.fps * 0.92 + (1 / dt) * 0.08
        if mask is not None:
            self._mask_raw = mask

        if hands is None:
            hands = self.tracker.process(frame, int((now - self.t0) * 1000))
        self._readings = self.gestures.update(hands, now)
        self._handle(self._readings, now)
        self.particles.update(dt)
        return self._render(frame, now)

    def close(self) -> None:
        if self.recorder.active:
            path = self.recorder.stop()
            print(f"Recording saved: {path}")
        if self._worker is not None:
            self._worker.stop()
        try:
            if self.cap is not None and hasattr(self.cap, "release"):
                self.cap.release()
        finally:
            for res in (self.tracker, self.segmenter):
                if res is not None and hasattr(res, "close"):
                    res.close()
            cv2.destroyAllWindows()

    # ------------------------------------------------------ interaction logic
    def _pick_primary(self, readings: list[HandReading]) -> HandReading | None:
        if not readings:
            return None
        for r in readings:
            if r.key == self.settings.dominant_hand:
                return r
        return readings[0]

    def _handle(self, readings: list[HandReading], now: float) -> None:
        h, w = self.size
        primary = self._pick_primary(readings)
        self._primary = primary
        if primary is not None:
            self._last_primary_t = now

        # Handwriting converts to text once the writer pauses.
        if (self.write.ids and self.active is None and now - self.write.last_t > self.WRITE_IDLE
                and (primary is None or primary.gesture != Gesture.DRAW)):
            self._finalize_write()

        # Radial menu has priority while open.
        if self.menu.is_open:
            self._end_interactions()
            self.mode = Mode.MENU
            if primary is None:
                if now - self._last_primary_t > 1.5:
                    self.menu.close(now)
                return
            if primary.gesture == Gesture.FIST:
                self.menu.close(now)
            else:
                self.menu.update(primary.pointer, primary.started(Gesture.PINCH), now)
            if not self.menu.is_open:
                self._suppress = True
            return

        # Two hands pinching: zoom / rotate / pan the canvas.
        pinchers = [r for r in readings if r.gesture == Gesture.PINCH]
        if len(pinchers) >= 2:
            self._end_interactions()
            a, b = pinchers[0].pinch_point, pinchers[1].pinch_point
            if self._pair_prev is not None:
                self.view.pinch(self._pair_prev[0], self._pair_prev[1], a, b)
            self._pair_prev = (a.copy(), b.copy())
            self._palm_since = None
            self.mode = Mode.TRANSFORM
            return
        if self._pair_prev is not None:
            self._pair_prev = None
            self.view.snap_rotation(self._screen_center())
            self._suppress = True

        if primary is None:
            if now - self._last_primary_t > self.LOST_GRACE:
                self._end_interactions()
                self._palm_since = None
                self._palm_prev = None
                self.swipe.reset()
                self.mode = Mode.AWAY
            return

        g = primary.gesture
        palm = primary.hand.palm_center
        palm_speed = 0.0
        if self._palm_prev is not None:
            palm_speed = float(np.linalg.norm(palm - self._palm_prev[1])) / max(now - self._palm_prev[0], 1e-3)
        self._palm_prev = (now, palm.copy())

        # Slides: a quick sideways sweep of the open hand changes slide. Only the open palm
        # counts, so moving the laser pointer (two fingers) quickly never flips the slide.
        if self.scene_name == "Slides" and g == Gesture.PALM:
            direction = self.swipe.update(palm, now, w)
            if direction:
                self._end_interactions()
                self._palm_since = None
                self._change_slide(-direction)
                return
        else:
            self.swipe.reset()

        if self._suppress:
            # After the menu or a transform, wait for a neutral pose before acting again.
            if g in (Gesture.DRAW, Gesture.PINCH):
                self.mode = Mode.READY
                return
            self._suppress = False

        if g == Gesture.PALM:
            self._end_interactions()
            if self._palm_since is None or palm_speed > 600:  # the menu needs a still hand
                self._palm_since = now
            if now - self._palm_since >= self.MENU_HOLD:
                self._palm_since = None
                self.menu.open(primary.pointer, now, (w, h))
                self.mode = Mode.MENU
            else:
                self.mode = Mode.CHARGING
            return
        self._palm_since = None

        if g == Gesture.DRAW:
            self._end_drag()
            if self.brush == "eraser":
                self._erase(primary)
                self.mode = Mode.ERASE
            else:
                self._draw(primary, now)
                self.mode = Mode.DRAW
            return
        self._end_stroke()
        self._end_erase()

        if g == Gesture.PINCH:
            self._drag_update(primary)
            return
        self._end_drag()

        if g == Gesture.HOVER and self.scene_name == "Slides":
            self._laser.append((now, primary.pointer.copy()))
            self.mode = Mode.LASER
            return
        self.mode = {Gesture.HOVER: Mode.HOVER, Gesture.FIST: Mode.PAUSED}.get(g, Mode.READY)

    def _end_interactions(self) -> None:
        self._end_stroke()
        self._end_erase()
        self._end_drag()

    # ---- drawing
    def _live_color(self, st: ActiveStroke) -> tuple[int, int, int]:
        if st.brush == "rainbow":
            return hue_color(st.seed + st.length * 0.35)
        return st.color

    def _draw(self, r: HandReading, now: float) -> None:
        p = r.pointer.astype(np.float32)
        scale = self.view.scale
        palm = r.hand.palm_size
        st = self.active
        if st is None:
            writing = self.brush == "write"
            st = ActiveStroke(group=self.doc.new_group(), color=self.color, brush=self.brush,
                              seed=float(self.rng.uniform(0, 180)), sym_center=self.sym_center.copy(),
                              sym=(1, False) if writing else self.sym, baseline_palm=palm,
                              width_ema=self.base_width)
            st.points.append(self.view.to_world(p)[0])
            st.widths.append(self.base_width * 0.45 / scale)
            st.last_screen, st.last_t = p.copy(), now
            st.anchor, st.anchor_t = p.copy(), now
            self.active = st
            self.live.clear()
            return
        if st.snapped:
            return

        # Holding still -> try to perfect the shape (not while hand-writing).
        if np.linalg.norm(p - st.anchor) > 7.0:
            st.anchor, st.anchor_t, st.snap_tried = p.copy(), now, False
        elif (st.brush != "write" and not st.snap_tried and now - st.anchor_t >= self.SNAP_HOLD
              and len(st.points) >= 8):
            st.snap_tried = True
            self._try_snap(st)
            if st.snapped:
                return

        move = float(np.linalg.norm(p - st.last_screen))
        if move < 1.5:
            return
        dt = max(now - st.last_t, 1e-3)
        speed = move / dt
        # "Pressure": push the hand toward the camera (bigger palm) for a thicker line.
        pressure = float(np.clip((palm / st.baseline_palm) ** 1.4, 0.55, 1.9))
        base = self.base_width
        if st.brush == "calligraphy":
            d = p - st.last_screen
            theta = math.atan2(float(d[1]), float(d[0]))
            target = base * 1.8 * (0.2 + 0.95 * abs(math.sin(theta - math.pi / 4))) * pressure
        else:
            target = base * pressure * float(np.clip(1.15 - speed / 3200.0, 0.65, 1.15))
        st.width_ema = 0.35 * target + 0.65 * st.width_ema
        taper = min(1.0, 0.45 + 0.11 * len(st.points))

        wp = self.view.to_world(p)[0]
        st.length += float(np.linalg.norm(wp - st.points[-1]))
        st.points.append(wp)
        st.widths.append(st.width_ema * taper / scale)
        st.last_screen, st.last_t = p.copy(), now
        self._paint_live(st)
        if st.brush in ("neon", "rainbow"):
            self.particles.emit(p, self._live_color(st), n=2)

    def _paint_live(self, st: ActiveStroke, full: bool = False) -> None:
        """Paint the newest segment (or the whole stroke) of every symmetric copy."""
        pts = np.array(st.points if full else st.points[-3:], np.float32)
        widths = np.array(st.widths if full else st.widths[-3:], np.float32) * self.view.scale
        if len(pts) < 2:
            return
        color = self._live_color(st)
        neon = st.brush == "neon"
        for copy in symmetric_copies(pts, st.sym_center, *st.sym):
            scr = self.view.to_screen(copy)
            if full:
                self.live.draw(scr, widths, color, neon)
            else:
                self.live.draw(scr[-2:], widths[-2:], color, neon, core_pts=scr, core_widths=widths)

    def _try_snap(self, st: ActiveStroke) -> None:
        pts = np.array(st.points, np.float32)
        symbol = match_symbol(pts)
        if symbol is not None:
            name, clean = symbol.name, symbol.points
        else:
            shape = recognize(pts)
            if shape is None:
                return
            name, clean = shape.name, shape.points
        widths = np.array(st.widths, np.float32)
        body = widths[len(widths) // 4:] if len(widths) > 8 else widths
        w = float(np.median(body))
        st.points = list(clean)
        st.widths = [w] * len(clean)
        st.snapped = name
        self.live.clear()
        self._paint_live(st, full=True)
        self._toast(f"{name} perfected")
        for copy in symmetric_copies(clean, st.sym_center, *st.sym):
            self.particles.burst(self.view.to_screen(copy), self._live_color(st), n=40)

    def _end_stroke(self) -> None:
        st = self.active
        if st is None:
            return
        self.active = None
        if not st.snapped and len(st.widths) > 3:
            k = min(6, len(st.widths) - 1)
            st.widths[-k:] = list(np.array(st.widths[-k:]) * np.linspace(1.0, 0.4, k))
        strokes = st.as_strokes()
        self.doc.execute(AddStrokes(strokes))
        if st.brush == "write":
            self.write.ids.extend(s.id for s in strokes)
            self.write.last_t = self.now
            if self.recognizer.available:
                pts = [s.points for s in self.doc.strokes_with_ids(self.write.ids)]
                self.write.reading = self.recognizer.read(pts)

    # ---- air writing
    def _finalize_write(self) -> None:
        session, self.write = self.write, WriteSession()
        strokes = self.doc.strokes_with_ids(session.ids)
        if not strokes:
            return
        if not self.recognizer.available:
            self._toast("Handwriting model missing  ·  run training/train_emnist.py")
            return
        pts = [s.points for s in strokes]
        reading = self.recognizer.read(pts)
        if reading is None or not reading.text.strip():
            return
        glyphs = group_glyphs(pts)
        lh = line_height(glyphs)
        tallest = max(g.height for g in glyphs)
        top = float(np.median([g.box[1] for g in glyphs if g.height >= 0.45 * tallest]))
        x0 = min(g.box[0] for g in glyphs)
        color = strokes[0].color
        group = self.doc.new_group()
        items = [make_text_stroke(reading.text, x0, top, lh, color, group)]
        if reading.result is not None:
            gap = 0.3 * items[0].font_size
            items.append(make_text_stroke(reading.result, float(items[0].points[1][0]) + gap, top, lh,
                                          Theme.ACCENT, group))
            self._toast(f"{reading.text}  {reading.result}")
        else:
            self._toast(f"Recognised  ·  {reading.text}")
        removed = [self.doc.remove_live(s) for s in strokes]
        self.doc.strokes.extend(items)
        self.doc.execute(Batch([RemoveStrokes(removed), AddStrokes(items)], "Write"), already_applied=True)
        for it in items:
            (x_0, y_0), (x_1, y_1) = it.points
            edge = np.array([[x_0, y_1], [x_1, y_1]], np.float32)
            self.particles.burst(self.view.to_screen(np.linspace(edge[0], edge[1], 20)), Theme.ACCENT, n=30)

    # ---- erasing
    def _erase(self, r: HandReading) -> None:
        if self._erased is None:
            self._erased = []
        radius = max(16.0, self.base_width * 2.6) / self.view.scale
        p = self.view.to_world(r.pointer)[0]
        hit = self.doc.hit_test(p, radius)
        while hit is not None:
            self._erased.append(self.doc.remove_live(hit))
            sample = hit.points[:: max(1, len(hit.points) // 24)]
            self.particles.burst(self.view.to_screen(sample), (200, 200, 210), n=24, speed=60)
            hit = self.doc.hit_test(p, radius)

    def _end_erase(self) -> None:
        if self._erased:
            self.doc.execute(RemoveStrokes(self._erased), already_applied=True)
        self._erased = None

    # ---- grab / pan
    def _drag_update(self, r: HandReading) -> None:
        p = r.pinch_point.astype(np.float32)
        if self._drag is None:
            hit = self.doc.hit_test(self.view.to_world(p)[0], 18.0 / self.view.scale)
            if hit is not None:
                self._drag = {"kind": "grab", "ids": self.doc.group_ids(hit.group), "last": p.copy(),
                              "total": np.zeros(2, np.float32)}
                self.mode = Mode.GRAB
            else:
                self._drag = {"kind": "pan", "last": p.copy()}
                self.mode = Mode.PAN
            return
        d = p - self._drag["last"]
        self._drag["last"] = p.copy()
        if self._drag["kind"] == "grab":
            wd = self.view.vec_to_world(d)
            self.doc.translate_ids(self._drag["ids"], wd)
            self._drag["total"] += wd
            self.mode = Mode.GRAB
        else:
            self.view.pan(float(d[0]), float(d[1]))
            self.mode = Mode.PAN

    def _end_drag(self) -> None:
        drag, self._drag = self._drag, None
        if drag and drag["kind"] == "grab" and float(np.linalg.norm(drag["total"])) > 0.5:
            self.doc.execute(MoveStrokes(drag["ids"], drag["total"]), already_applied=True)

    # ------------------------------------------------------------- actions
    def _set_color(self, i: int) -> None:
        self.color_idx = i
        if self.brush == "eraser":
            self.brush = "ink"
        self._toast(f"Color  ·  {PALETTE[i][0]}")

    def _set_brush(self, b: str) -> None:
        if self.write.ids and b != "write":
            self._finalize_write()
        self.brush = b
        if b == "write" and not self.recognizer.available:
            self._toast("Air Write needs models/emnist_cnn.onnx  ·  run training/train_emnist.py")
        else:
            self._toast(f"Brush  ·  {BRUSH_LABELS[b]}")

    def _set_size(self, i: int) -> None:
        self.size_idx = max(0, min(i, len(SIZES) - 1))
        self._toast(f"Size  ·  {SIZES[self.size_idx][0]}")

    def _set_symmetry(self, i: int) -> None:
        self.sym_idx = i % len(SYMMETRY)
        self.sym_center = self._screen_center_world()
        self._toast(f"Symmetry  ·  {SYMMETRY[self.sym_idx][0]}")

    def _set_scene(self, i: int) -> None:
        self._end_interactions()
        if self.write.ids:
            self._finalize_write()
        self.scene = i % len(SCENES)
        if self.scene_name == "Slides":
            if not self.deck.loaded:
                self.deck.load()
            self.view.reset()
            self.doc = self.slide_docs.setdefault(self.slide_idx, Document())
            self._toast(f"Slides  ·  {self.slide_idx + 1} / {max(len(self.deck), 1)}")
        else:
            self.doc = self.main_doc
            self._toast(f"Scene  ·  {self.scene_name}")

    def _change_slide(self, delta: int) -> None:
        if self.scene_name != "Slides" or not len(self.deck):
            return
        self._end_interactions()
        if self.write.ids:
            self._finalize_write()
        self.slide_idx = (self.slide_idx + delta) % len(self.deck)
        self.doc = self.slide_docs.setdefault(self.slide_idx, Document())
        self._laser.clear()
        self._toast(f"Slide  {self.slide_idx + 1} / {len(self.deck)}")

    def _toggle_depth(self) -> None:
        self.ink_behind = not self.ink_behind
        self._toast("Ink behind you" if self.ink_behind else "Ink in front of you")

    def _record_label(self) -> str:
        if not self.recorder.active:
            return "Off"
        s = int(self.recorder.elapsed(self.now))
        return f"{s // 60:02d}:{s % 60:02d}"

    def _toggle_record(self) -> None:
        if self.recorder.active:
            path = self.recorder.stop()
            self._toast(f"Recording saved  ·  exports/{path.name}")
            print(f"Recording saved: {path}")
        else:
            try:
                self.recorder.start(self.settings.export_dir, self.size, 30.0, self.now)
                self._toast("Recording")
            except IOError as exc:
                self._toast(f"Could not record  ·  {exc}")

    def _reset_view(self) -> None:
        self.view.reset()
        self.sym_center = self._screen_center_world()
        self._toast("View reset")

    def _undo(self) -> None:
        self._end_interactions()
        self.write = WriteSession()
        self._toast("Undo" if self.doc.undo() else "Nothing to undo")

    def _redo(self) -> None:
        self._end_interactions()
        self._toast("Redo" if self.doc.redo() else "Nothing to redo")

    def _clear(self) -> None:
        self._end_interactions()
        self.write = WriteSession()
        if not self.doc.strokes:
            self._toast("Canvas is already empty")
            return
        self.doc.execute(ClearAll(self.doc.strokes))
        self._toast("Canvas cleared  ·  undo to restore")

    def _save(self) -> None:
        self._end_interactions()
        if self.write.ids:
            self._finalize_write()
        if not self.doc.strokes:
            self._toast("Nothing to save yet")
            return
        snapshot = self._canvas(self._last_frame, guides=False) if self._last_frame is not None else None
        paths = export_document(self.doc, self.settings.export_dir, snapshot)
        self._toast(f"Saved  ·  exports/{paths['png'].name}")
        print("Saved:", *(str(p) for p in paths.values()), sep="\n  ")

    def on_key(self, key: int) -> bool:
        """Returns False to quit."""
        ch = chr(key).lower() if 0 <= key < 256 else ""
        if key == 27 or ch == "q":
            return False
        if ch == "h":
            self.show_help = not self.show_help
        elif ch == "d":
            self.debug = not self.debug
        elif ch == "b":
            self._set_scene(self.scene + 1)
        elif ch == "z":
            self._undo()
        elif ch == "y":
            self._redo()
        elif ch == "c":
            self._clear()
        elif ch == "s":
            self._save()
        elif ch and ch in "123456":
            self._set_brush(BRUSHES[int(ch) - 1])
        elif ch == "[":
            self._set_size(self.size_idx - 1)
        elif ch == "]":
            self._set_size(self.size_idx + 1)
        elif ch == "n":
            self._set_color((self.color_idx + 1) % len(PALETTE))
        elif ch == "x":
            self._set_symmetry(self.sym_idx + 1)
        elif ch == "r":
            self._reset_view()
        elif ch == "p":
            self.show_pip = not self.show_pip
        elif ch == "v":
            self._toggle_record()
        elif ch == "g":
            self._toggle_depth()
        elif ch == ",":
            self._change_slide(-1)
        elif ch == ".":
            self._change_slide(1)
        elif ch == "m":
            if self.menu.is_open:
                self.menu.close(self.now)
            else:
                h, w = self.size
                self.menu.open(self._screen_center(), self.now, (w, h))
        elif ch == "f":
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        return True

    # ------------------------------------------------------------- rendering
    def _studio_bg(self) -> np.ndarray:
        if self._bg_key != self.view.version:
            self._bg = self._bg_base.copy()
            draw_dot_grid(self._bg, self.view)
            self._bg_key = self.view.version
        return self._bg

    def _slides_bg(self) -> np.ndarray:
        """Studio background with the current slide as a card (follows zoom/pan)."""
        if not self.deck.loaded:
            self.deck.load()
        key = (self.slide_idx, self.view.version, len(self.deck))
        if key == self._slide_key:
            return self._slide_bg
        h, w = self.size
        bg = self._studio_bg().copy()
        if len(self.deck):
            i = self.slide_idx % len(self.deck)
            img = self.deck.image(i)
            x, y, cw, ch = self.deck.card_rect(i)
            fill, _ = rounded_rect_masks(cw, ch, 16)
            T = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)
            A = (self.view.M @ T)[:2]
            alpha = cv2.warpAffine(fill, A, (w, h), flags=cv2.INTER_LINEAR)
            shadow = cv2.GaussianBlur(np.roll(alpha, 14, axis=0), (0, 0), 18) * 0.55
            bg = mix(bg, solid_like(bg, (0, 0, 0)), shadow)
            slide = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR)
            bg = mix(bg, slide, alpha)
        else:
            self.text.draw(bg, "Add images or PDFs to the slides folder", (w // 2, h // 2), 22,
                           Theme.TEXT_DIM, "light", anchor="cm")
        self._slide_bg, self._slide_key = bg, key
        return bg

    def _background(self, frame: np.ndarray) -> np.ndarray:
        scene = self.scene_name
        if scene == "Studio":
            return self._studio_bg().copy()
        if scene == "Slides":
            return self._slides_bg().copy()
        return cv2.addWeighted(frame, 0.6, self._bg_base, 0.35, 0)

    def _stroke_layers(self) -> tuple[list, bool]:
        """Rendered committed strokes. Returns (layers, cacheable). Re-rendering everything
        is avoided while the user is zooming/panning (warp the last render instead) or
        dragging a stroke (static strokes rendered once, only the moving group per frame)."""
        drag = self._drag
        if drag and drag["kind"] == "grab":
            if self._grab_static is None or self._grab_static[0] is not drag:
                ids = set(drag["ids"])
                rest = [s for s in self.doc.strokes if s.id not in ids]
                self._grab_static = (drag, render_strokes(rest, self.view, self.size))
            moving = render_strokes(self.doc.strokes_with_ids(drag["ids"]), self.view, self.size)
            return [self._grab_static[1], moving], False
        self._grab_static = None

        doc_key = (id(self.doc), self.doc.version)
        if self._layers is not None and self._layers_key[0] == doc_key:
            if self._layers_key[1] == self.view.version:
                return [self._layers], True
            if self.mode in (Mode.TRANSFORM, Mode.PAN):
                A = (self.view.M @ np.linalg.inv(self._layers_M))[:2]
                return [warp_layers(self._layers, A)], False
        self._layers = render_strokes(self.doc.strokes, self.view, self.size)
        self._layers_key = (doc_key, self.view.version)
        self._layers_M = self.view.M.copy()
        return [self._layers], True

    def _person_mask(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Smoothed full-resolution person mask and a soft rim-light mask around it."""
        raw = self._mask_raw
        if raw is None:
            return None
        if self._mask_smooth is None or self._mask_smooth.shape != raw.shape:
            self._mask_smooth = raw.copy()
        else:
            self._mask_smooth = 0.55 * raw + 0.45 * self._mask_smooth  # temporal smoothing
        m = np.clip((self._mask_smooth - 0.3) / 0.4, 0.0, 1.0).astype(np.float32)
        rim = np.clip(cv2.GaussianBlur(m, (0, 0), 4) - m, 0.0, 1.0) * 1.6
        h, w = self.size
        full = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        full = cv2.GaussianBlur(full, (0, 0), 1.6 * w / m.shape[1] / 2)  # removes upscaling stair-steps
        return full, cv2.resize(np.clip(rim, 0, 1), (w, h), interpolation=cv2.INTER_LINEAR)

    def _ink(self, out: np.ndarray, layers: list, guides: bool) -> None:
        if guides:
            self._draw_symmetry_guides(out)
        for layer in layers:
            composite(out, layer)
        if self.active is not None:
            composite(out, self.live.layers())

    def _canvas(self, frame: np.ndarray, guides: bool = True) -> np.ndarray:
        """Background + artwork, without any UI (also used for the saved snapshot)."""
        layers, cacheable = self._stroke_layers()
        scene = self.scene_name

        if scene == "Presenter":
            masks = self._person_mask()
            if masks is None:
                out = cv2.addWeighted(frame, 0.6, self._bg_base, 0.35, 0)
                self._ink(out, layers, guides)
                return out
            person, rim = masks
            bg = self._studio_bg()
            if self.ink_behind:
                out = bg.copy()
                self._ink(out, layers, guides)
                out = mix(out, frame, person)
                return mix(out, solid_like(out, Theme.ACCENT), rim * 0.45)
            out = mix(bg, frame, person)
            out = mix(out, solid_like(out, Theme.ACCENT), rim * 0.45)
            self._ink(out, layers, guides)
            return out

        if scene in ("Studio", "Slides") and cacheable and guides:
            if scene == "Slides":
                self._slides_bg()  # refresh the slide card first so its key is current
            key = (scene, self._slide_key if scene == "Slides" else None, self._layers_key, self.sym_idx,
                   float(self.sym_center[0]), float(self.sym_center[1]), self.view.version)
            if key != self._canvas_key:
                base = self._background(frame)
                self._draw_symmetry_guides(base)
                for layer in layers:
                    composite(base, layer)
                self._canvas_cache, self._canvas_key = base, key
            out = self._canvas_cache.copy()
            if self.active is not None:
                composite(out, self.live.layers())
            return out

        out = self._background(frame)
        self._ink(out, layers, guides)
        return out

    def _render(self, frame: np.ndarray, now: float) -> np.ndarray:
        self._last_frame = frame
        out = self._canvas(frame)
        self._draw_selection(out)
        self._draw_write_preview(out, now)
        self.particles.draw(out)
        if self.scene_name == "Camera":
            for r in self._readings:
                draw_skeleton(out, r.hand.pts)
        elif self.show_pip and self.scene_name == "Studio":
            self._draw_pip(out, frame)
        self._draw_cursors(out, now)
        self.menu.draw(out, self.text, now)
        self._draw_hud(out, now)
        self.toasts.draw(out, self.text, now)
        if self.show_help:
            self._draw_help(out)
        if self.debug:
            self._draw_debug(out)
        self._draw_splash(out, now)
        return out

    def _draw_symmetry_guides(self, out: np.ndarray) -> None:
        n, mirror = self.sym
        if n == 1 and not mirror:
            return
        c = self.view.to_screen(self.sym_center)[0]
        rot = self.view.angle
        length = 3000.0
        angles = [2 * math.pi * k / n - math.pi / 2 for k in range(n)] if n > 1 else []
        lines = [(a, False) for a in angles]
        if mirror:
            lines += [(math.pi / 2, True)]
        for a, full in lines:
            d = np.array([math.cos(a + rot), math.sin(a + rot)], np.float32)
            p0 = c - d * length if (full or n == 1) else c
            p1 = c + d * length
            cv2.line(out, tuple(np.round(p0 * 16).astype(int)), tuple(np.round(p1 * 16).astype(int)),
                     Theme.GUIDE, 1, cv2.LINE_AA, 4)
        cv2.circle(out, tuple(np.round(c * 16).astype(int)), 5 * 16, Theme.ACCENT, 1, cv2.LINE_AA, 4)

    def _draw_selection(self, out: np.ndarray) -> None:
        if not (self._drag and self._drag["kind"] == "grab"):
            return
        strokes = self.doc.strokes_with_ids(self._drag["ids"])
        if not strokes:
            return
        b = np.array([s.bounds() for s in strokes])
        x0, y0, x1, y1 = b[:, 0].min() - 8, b[:, 1].min() - 8, b[:, 2].max() + 8, b[:, 3].max() + 8
        corners = self.view.to_screen([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        for i in range(4):
            c = corners[i]
            for j in (i - 1, (i + 1) % 4):
                d = corners[j] - c
                d = d / max(float(np.linalg.norm(d)), 1e-6) * 16
                cv2.line(out, tuple(np.round(c * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
                         Theme.ACCENT, 2, cv2.LINE_AA, 4)

    def _draw_write_preview(self, out: np.ndarray, now: float) -> None:
        """Live recognition: a floating pill above the handwriting shows what Maestro reads."""
        reading = self.write.reading
        if not self.write.ids or reading is None:
            return
        strokes = self.doc.strokes_with_ids(self.write.ids)
        if not strokes:
            return
        b = np.array([s.bounds() for s in strokes])
        corners = self.view.to_screen([[b[:, 0].min(), b[:, 1].min()], [b[:, 2].max(), b[:, 1].min()]])
        cx = float(corners[:, 0].mean())
        top = float(corners[:, 1].min())
        text = reading.text + (f"  {reading.result}" if reading.result is not None else "")
        x, y, pw, ph = pill(out, self.text, "      " + text, int(cx), int(max(80, top - 56)), 15, Theme.TEXT,
                            "semibold", height=38, pad=18, anchor="c", opacity=0.72)
        wait = 0.0 if self.active is not None else (now - self.write.last_t) / self.WRITE_IDLE
        cv2.circle(out, ((x + 22) * 16, (y + ph // 2) * 16), 7 * 16, Theme.TEXT_DIM, 1, cv2.LINE_AA, 4)
        draw_arc(out, (x + 22, y + ph // 2), 7, wait, Theme.ACCENT, 2)

    def _draw_pip(self, out: np.ndarray, frame: np.ndarray) -> None:
        h, w = self.size
        pw, ph = 288, 162
        x, y = w - pw - 24, 84
        small = cv2.resize(frame[::2, ::2], (pw, ph), interpolation=cv2.INTER_AREA)
        for r in self._readings:
            draw_skeleton(small, r.hand.pts * (pw / w), thin=True)
        paste_rounded(out, small, x, y, 14)
        cv2.circle(out, ((x + 18) * 16, (y + 18) * 16), 4 * 16, Theme.LIVE, -1, cv2.LINE_AA, 4)
        self.text.draw(out, "LIVE", (x + 28, y + 18), 11, Theme.TEXT, "semibold", anchor="lm", tracking=1.5)

    def _draw_laser(self, out: np.ndarray, now: float) -> None:
        self._laser = [(t, p) for t, p in self._laser if now - t < 0.35]
        if not self._laser:
            return
        pts = np.array([p for _, p in self._laser], np.float32)
        h, w = out.shape[:2]
        x0, y0 = np.maximum(pts.min(axis=0) - 30, 0).astype(int)
        x1, y1 = np.minimum(pts.max(axis=0) + 30, [w, h]).astype(int)
        if x1 <= x0 or y1 <= y0:
            return
        # Alpha-blended (not additive) so the red stays red on bright slides too.
        glow = np.zeros((y1 - y0, x1 - x0), np.uint8)
        core = np.zeros_like(glow)
        local = pts - (x0, y0)
        n = len(local)
        for i in range(1, n):
            f = i / n
            cv2.line(glow, tuple(np.round(local[i - 1] * 16).astype(int)), tuple(np.round(local[i] * 16).astype(int)),
                     int(200 * f), max(1, int(7 * f)), cv2.LINE_AA, 4)
        tip = tuple(np.round(local[-1] * 16).astype(int))
        cv2.circle(glow, tip, 15 * 16, 120, -1, cv2.LINE_AA, 4)
        glow = cv2.GaussianBlur(glow, (0, 0), 3)
        cv2.circle(core, tip, 6 * 16, 255, -1, cv2.LINE_AA, 4)
        roi = out[y0:y1, x0:x1]
        red = mix(roi, solid_like(roi, Theme.LIVE), np.maximum(glow, core).astype(np.float32) / 255.0)
        hot = np.zeros_like(core)
        cv2.circle(hot, tip, 3 * 16, 255, -1, cv2.LINE_AA, 4)
        roi[:] = mix(red, solid_like(red, (225, 225, 255)), hot.astype(np.float32) / 255.0)

    def _draw_cursors(self, out: np.ndarray, now: float) -> None:
        if self.menu.is_open:
            if self._primary is not None:
                p = self._primary.pointer
                c = tuple(np.round(p * 16).astype(int))
                cv2.circle(out, c, 7 * 16, Theme.ACCENT, -1, cv2.LINE_AA, 4)
                cv2.circle(out, c, 12 * 16, Theme.TEXT, 1, cv2.LINE_AA, 4)
            return

        if self.mode == Mode.TRANSFORM and self._pair_prev is not None:
            a, b = self._pair_prev
            cv2.line(out, tuple(np.round(a * 16).astype(int)), tuple(np.round(b * 16).astype(int)),
                     Theme.ACCENT, 1, cv2.LINE_AA, 4)
            for p in (a, b):
                cv2.circle(out, tuple(np.round(p * 16).astype(int)), 12 * 16, Theme.ACCENT, 2, cv2.LINE_AA, 4)
            mid = (a + b) / 2
            label = f"{self.view.scale * 100:.0f}%   ·   {math.degrees(self.view.angle):+.0f}°"
            pill(out, self.text, label, int(mid[0]), int(mid[1]) - 50, 13, Theme.TEXT, "semibold", anchor="c")
            return

        if self.mode == Mode.LASER:
            self._draw_laser(out, now)
            return

        for r in self._readings:
            p = r.pointer
            c = tuple(np.round(p * 16).astype(int))
            if r is not self._primary:
                cv2.circle(out, c, 9 * 16, Theme.TEXT_DIM, 1, cv2.LINE_AA, 4)
                continue
            if self.mode == Mode.DRAW:
                rad = max(2.0, (self.active.width_ema if self.active else self.base_width) / 2)
                col = self._live_color(self.active) if self.active else self.color
                cv2.circle(out, c, int(rad * 16), col, -1, cv2.LINE_AA, 4)
                cv2.circle(out, c, int((rad + 6) * 16), Theme.TEXT, 1, cv2.LINE_AA, 4)
                st = self.active
                if st and st.brush != "write" and not st.snapped and not st.snap_tried and len(st.points) >= 8:
                    held = now - st.anchor_t
                    if held > 0.15:
                        draw_arc(out, p, rad + 11, (held - 0.15) / (self.SNAP_HOLD - 0.15), Theme.ACCENT, 2)
            elif self.mode == Mode.ERASE or (self.brush == "eraser" and r.gesture == Gesture.HOVER):
                rad = max(16.0, self.base_width * 2.6)
                cv2.circle(out, c, int(rad * 16), Theme.TEXT, 1, cv2.LINE_AA, 4)
                cv2.circle(out, c, 2 * 16, Theme.TEXT, -1, cv2.LINE_AA, 4)
            elif r.gesture == Gesture.PINCH or self.mode in (Mode.GRAB, Mode.PAN):
                q = tuple(np.round(r.pinch_point * 16).astype(int))
                col = Theme.ACCENT if self.mode == Mode.GRAB else Theme.TEXT
                cv2.circle(out, q, 14 * 16, col, 2, cv2.LINE_AA, 4)
                cv2.circle(out, q, 3 * 16, col, -1, cv2.LINE_AA, 4)
            elif self.mode == Mode.CHARGING and self._palm_since is not None:
                prog = (now - self._palm_since) / self.MENU_HOLD
                cv2.circle(out, c, 22 * 16, Theme.TEXT_DIM, 1, cv2.LINE_AA, 4)
                draw_arc(out, p, 22, prog, Theme.ACCENT, 3)
            elif r.gesture == Gesture.FIST:
                cv2.circle(out, c, 5 * 16, Theme.TEXT_DIM, -1, cv2.LINE_AA, 4)
            else:
                cv2.circle(out, c, 10 * 16, self.color if self.brush != "eraser" else Theme.TEXT, 2,
                           cv2.LINE_AA, 4)
                cv2.circle(out, c, 2 * 16, Theme.TEXT, -1, cv2.LINE_AA, 4)

    def _status_text(self) -> str:
        if self.mode == Mode.TRANSFORM:
            return f"Zoom {self.view.scale * 100:.0f}%"
        if self.mode == Mode.DRAW and self.active and self.active.snapped:
            return f"{self.active.snapped} locked"
        if self.mode == Mode.DRAW and self.brush == "write":
            return "Writing"
        return self.mode.value

    def _hint(self) -> str:
        if self.mode in (Mode.MENU, Mode.GRAB, Mode.TRANSFORM, Mode.ERASE, Mode.LASER):
            return HINTS[self.mode]
        if self.brush == "write":
            return WRITE_HINT
        if self.scene_name == "Slides":
            return SLIDES_HINT
        return HINTS.get(self.mode, DEFAULT_HINT)

    def _draw_hud(self, out: np.ndarray, now: float) -> None:
        h, w = self.size
        T = self.text

        # Brand (top-left)
        bw, _ = T.measure("MAESTRO", 16, "semibold", 5)
        scene = self.scene_name
        sw, _ = T.measure(scene, 13)
        glass_panel(out, 20, 20, 20 + bw + 18 + sw + 18, 44)
        T.draw(out, "MAESTRO", (40, 42), 16, Theme.ACCENT, "semibold", anchor="lm", tracking=5)
        cv2.line(out, (40 + bw + 8, 33), (40 + bw + 8, 51), Theme.TEXT_DIM, 1, cv2.LINE_AA)
        T.draw(out, scene, (40 + bw + 18, 42), 13, Theme.TEXT_DIM, anchor="lm")

        # Tools (top-centre)
        parts = [PALETTE[self.color_idx][0] if self.brush != "eraser" else "—",
                 BRUSH_LABELS[self.brush], SIZES[self.size_idx][0]]
        if self.sym_idx:
            parts.append(SYMMETRY[self.sym_idx][0])
        if abs(self.view.scale - 1) > 0.01 or abs(self.view.angle) > 0.01:
            parts.append(f"{self.view.scale * 100:.0f}%")
        label = "   ·   ".join(parts)
        tw, _ = T.measure(label, 13)
        pw = tw + 62
        px = w // 2 - pw // 2
        glass_panel(out, px, 20, pw, 44)
        dot = (px + 26, 42)
        if self.brush == "eraser":
            cv2.circle(out, (dot[0] * 16, dot[1] * 16), 7 * 16, Theme.TEXT, 1, cv2.LINE_AA, 4)
        elif self.brush == "rainbow":
            for k in range(6):
                cv2.ellipse(out, (dot[0] * 16, dot[1] * 16), (7 * 16, 7 * 16), 0, k * 60, k * 60 + 60,
                            hue_color(k * 30), -1, cv2.LINE_AA, 4)
        else:
            cv2.circle(out, (dot[0] * 16, dot[1] * 16), 7 * 16, self.color, -1, cv2.LINE_AA, 4)
        T.draw(out, label, (px + 44, 42), 13, Theme.TEXT, anchor="lm")

        # Status (top-right)
        status = self._status_text()
        fps = f"{self.fps:.0f} fps"
        stw, _ = T.measure(status, 13, "semibold")
        fw, _ = T.measure(fps, 12)
        sw_total = stw + fw + 50
        sx = w - 20 - sw_total
        glass_panel(out, sx, 20, sw_total, 44)
        dot_col = Theme.ACCENT if self.mode not in (Mode.AWAY, Mode.PAUSED) else Theme.TEXT_DIM
        cv2.circle(out, ((sx + 18) * 16, 42 * 16), 4 * 16, dot_col, -1, cv2.LINE_AA, 4)
        T.draw(out, status, (sx + 30, 42), 13, Theme.TEXT, "semibold", anchor="lm")
        T.draw(out, fps, (sx + 30 + stw + 10, 42), 12, Theme.TEXT_DIM, anchor="lm")

        # Recording indicator (left of the status pill)
        if self.recorder.active:
            rec = f"REC  {self._record_label()}"
            rw, _ = T.measure(rec, 13, "semibold")
            rx = sx - 12 - (rw + 46)
            glass_panel(out, rx, 20, rw + 46, 44)
            pulse = 0.55 + 0.45 * (math.sin(now * 5) > 0)
            col = tuple(int(c * pulse) for c in Theme.LIVE)
            cv2.circle(out, ((rx + 20) * 16, 42 * 16), 6 * 16, col, -1, cv2.LINE_AA, 4)
            T.draw(out, rec, (rx + 34, 42), 13, Theme.TEXT, "semibold", anchor="lm")

        # Slide counter (bottom-right)
        if scene == "Slides" and len(self.deck):
            pill(out, T, f"{self.slide_idx + 1}  /  {len(self.deck)}", w - 24, h - 58, 13, Theme.TEXT,
                 "semibold", anchor="r")

        # Hint (bottom-centre)
        pill(out, T, self._hint(), w // 2, h - 58, 12, Theme.TEXT_DIM, anchor="c", height=34, pad=18)

        if self.mode == Mode.AWAY and now - self.t0 > 2.6:
            pulse = 0.55 + 0.35 * math.sin((now - self.t0) * 2.4)
            T.draw(out, "Raise your hand to begin", (w // 2, h // 2), 24, Theme.TEXT, "light",
                   anchor="cm", alpha=pulse)

    def _draw_help(self, out: np.ndarray) -> None:
        h, w = self.size
        gestures = [
            ("Index finger", "Draw"),
            ("Index + middle", "Hover without drawing"),
            ("Hold still at stroke end", "Perfect the shape or symbol"),
            ("Open palm (hold)", "Radial menu"),
            ("Pinch on a stroke", "Grab & move it"),
            ("Pinch on empty space", "Pan the canvas"),
            ("Pinch with both hands", "Zoom & rotate"),
            ("Push hand toward camera", "Press harder (thicker)"),
            ("Air Write tool", "Write, pause → typed text"),
            ("Write  12 + 7 =", "Maestro solves it"),
            ("Swipe (Slides)", "Next / previous slide"),
            ("Two fingers (Slides)", "Laser pointer"),
            ("Fist", "Pause / close menu"),
        ]
        keys = [
            ("1 – 6", "Ink, Neon, Calligraphy, Prism, Eraser, Write"),
            ("[  ]", "Brush size"),
            ("N", "Next colour"),
            ("X", "Symmetry"),
            ("Z  /  Y", "Undo  /  Redo"),
            ("C", "Clear"),
            ("S", "Save PNG + SVG"),
            ("V", "Record video"),
            ("B", "Next scene"),
            ("G", "Ink in front / behind you"),
            (",  .", "Previous / next slide"),
            ("M", "Menu"),
            ("R", "Reset view"),
            ("P", "Camera preview"),
            ("F", "Fullscreen"),
            ("Esc", "Quit"),
        ]
        rows = max(len(gestures), len(keys))
        pw, ph = 900, 80 + 25 * rows
        x, y = w // 2 - pw // 2, max(70, h // 2 - ph // 2)
        glass_panel(out, x, y, pw, ph, r=22, opacity=0.82)
        T = self.text
        T.draw(out, "GESTURES", (x + 36, y + 34), 12, Theme.ACCENT, "semibold", anchor="lm", tracking=2)
        T.draw(out, "SHORTCUTS", (x + pw // 2 + 30, y + 34), 12, Theme.ACCENT, "semibold", anchor="lm", tracking=2)
        for i, (a, b) in enumerate(gestures):
            yy = y + 68 + i * 25
            T.draw(out, a, (x + 36, yy), 13, Theme.TEXT, "semibold", anchor="lm")
            T.draw(out, b, (x + 236, yy), 13, Theme.TEXT_DIM, anchor="lm")
        for i, (a, b) in enumerate(keys):
            yy = y + 68 + i * 25
            T.draw(out, a, (x + pw // 2 + 30, yy), 13, Theme.TEXT, "semibold", anchor="lm")
            T.draw(out, b, (x + pw // 2 + 110, yy), 13, Theme.TEXT_DIM, anchor="lm")

    def _draw_debug(self, out: np.ndarray) -> None:
        lat = getattr(self.tracker, "latency_ms", 0.0)
        self.text.draw(out, f"tracker {lat:.1f} ms", (24, 80), 12, Theme.TEXT_DIM)
        for r in self._readings:
            for i, (x, y) in enumerate(r.hand.pts):
                self.text.draw(out, str(i), (x + 4, y - 4), 10, Theme.TEXT_DIM)
            info = f"{r.key}  raw={r.raw.value}  stable={r.gesture.value}  pinch={pinch_ratio(r.hand):.2f}"
            wx, wy = r.hand.pts[0]
            self.text.draw(out, info, (wx, wy + 18), 12, Theme.ACCENT, anchor="ct")

    def _draw_splash(self, out: np.ndarray, now: float) -> None:
        t = now - self.t0
        if t > 2.6:
            return
        h, w = self.size
        fade = 1.0 if t < 1.7 else max(0.0, 1.0 - (t - 1.7) / 0.9)
        out[:] = cv2.addWeighted(out, 1.0 - 0.9 * fade, self._bg_base, 0.9 * fade, 0)
        appear = ease_out(t / 0.7) * fade
        self.text.draw(out, "MAESTRO", (w // 2, h // 2 - 24), 62, Theme.TEXT, "light",
                       anchor="cm", alpha=appear, tracking=22)
        line = int(240 * ease_out((t - 0.3) / 0.8))
        if line > 0:
            cv2.line(out, (w // 2 - line // 2, h // 2 + 22), (w // 2 + line // 2, h // 2 + 22),
                     Theme.ACCENT, 1, cv2.LINE_AA)
        self.text.draw(out, "Conduct your canvas", (w // 2, h // 2 + 52), 18, Theme.TEXT_DIM,
                       anchor="cm", alpha=ease_out((t - 0.5) / 0.6) * fade)


def draw_skeleton(img: np.ndarray, pts: np.ndarray, thin: bool = False) -> None:
    p = np.round(np.asarray(pts) * 16).astype(int)
    th = 1 if thin else 2
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, tuple(p[a]), tuple(p[b]), Theme.SKELETON, th, cv2.LINE_AA, 4)
    for i in range(21):
        r = (3 if i in FINGER_TIPS else 2) * (1 if thin else 1.4)
        col = Theme.ACCENT if i in FINGER_TIPS else Theme.SKELETON
        cv2.circle(img, tuple(p[i]), int(r * 16), col, -1, cv2.LINE_AA, 4)
