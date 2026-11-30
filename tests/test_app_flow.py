"""End-to-end runs of the app with scripted synthetic hands (no camera, no window).

Set MAESTRO_SNAPSHOTS=<dir> to also write key frames as PNGs for visual review.
"""
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from maestro.app import MaestroApp, Mode
from maestro.config import Settings
from maestro.geometry import resample
from maestro.handwriting import MODEL_PATH
from maestro.symbols import TEMPLATES

from .synthetic import draw_hand, hover_hand, palm_hand, pinch_hand


class FakeTracker:
    latency_ms = 4.0

    def __init__(self):
        self.hands = []

    def process(self, frame, ts):
        return list(self.hands)

    def close(self):
        pass


class Driver:
    def __init__(self, tmp: Path | None):
        self.tracker = FakeTracker()
        base = Path(tmp) if tmp else Path(os.environ.get("TEMP", ".")) / "maestro_bench"
        settings = Settings(export_dir=base / "exports", slides_dir=base / "slides")
        self.app = MaestroApp(settings, capture=object(), tracker=self.tracker)
        self.t = self.app.t0 + 3.0  # skip the splash
        rng = np.random.default_rng(1)
        self.frame = rng.integers(30, 90, (720, 1280, 3), dtype=np.uint8)
        self.snap_dir = os.environ.get("MAESTRO_SNAPSHOTS")
        self.out = None
        self.pos = np.array([640.0, 360.0])

    def tick(self, *hands, n=1, mask=None):
        for _ in range(n):
            self.tracker.hands = list(hands)
            self.t += 1 / 30
            # frames are fed pre-mirrored; the fake tracker ignores pixels anyway
            self.out = self.app.step(self.frame, self.t, mirror=False, mask=mask)
        return self.out

    def move_to(self, p, frames=6):
        """Hover smoothly to p (so the smoothing filter does not lag behind a teleport)."""
        p = np.asarray(p, float)
        for k in range(1, frames + 1):
            self.tick(hover_hand(self.pos + (p - self.pos) * k / frames))
        self.tick(hover_hand(p), n=3)
        self.pos = p

    def stroke(self, points, hold=0, step=6.0):
        pts = np.asarray(points, np.float32)
        n = max(2, int(sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)) / step))
        path = resample(pts, n)
        self.move_to(path[0])
        for p in path:
            self.tick(draw_hand(p))
        if hold:
            self.tick(draw_hand(path[-1]), n=hold)
        self.tick(hover_hand(path[-1]), n=3)
        self.pos = np.asarray(path[-1], float)

    def snap(self, name):
        if self.snap_dir:
            Path(self.snap_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(self.snap_dir) / f"{name}.png"), self.out)


def test_full_flow(tmp_path):
    d = Driver(tmp_path)
    app = d.app

    d.tick(n=5)
    assert app.mode == Mode.AWAY

    # 1) Draw a wobbly circle, hold still -> perfected into a Circle.
    cx, cy, r = 470, 380, 150
    for i in range(70):
        a = 2 * math.pi * i / 66
        d.tick(draw_hand((cx + r * math.cos(a) + 3 * math.sin(i), cy + r * math.sin(a))))
    assert app.mode == Mode.DRAW and app.active is not None
    last = (cx + r * math.cos(2 * math.pi * 69 / 66), cy + r * math.sin(2 * math.pi * 69 / 66))
    d.tick(draw_hand(last), n=25)
    assert app.active.snapped == "Circle"
    d.snap("01_circle_snapped")
    d.tick(hover_hand(last), n=3)
    assert app.active is None and len(app.doc.strokes) == 1
    d.pos = np.array(last)

    # 2) Neon wave with kaleidoscope symmetry.
    app._set_brush("neon")
    app._set_symmetry(3)
    app._set_color(4)
    d.move_to((660, 300))
    for i in range(45):
        d.tick(draw_hand((660 + i * 4, 300 + 40 * math.sin(i / 5))))
    d.tick(hover_hand((840, 300)), n=3)
    d.pos = np.array([840.0, 300.0])
    assert len(app.doc.strokes) == 1 + 16
    d.snap("02_neon_kaleido")

    # 3) Prism stroke with pressure (hand grows mid-stroke), then calligraphy.
    app._set_symmetry(0)
    app._set_brush("rainbow")
    d.move_to((150, 600))
    for i in range(40):
        d.tick(draw_hand((150 + i * 6, 600 - i * 2), scale=1.0 + i / 50))
    d.tick(hover_hand((400, 520)), n=3)
    widths = app.doc.strokes[-1].widths
    assert widths[len(widths) // 2:].mean() > widths[: len(widths) // 4].mean()
    app._set_brush("calligraphy")
    app._set_color(1)
    d.pos = np.array([400.0, 520.0])
    d.move_to((990, 560))
    for i in range(40):
        d.tick(draw_hand((900 + 90 * math.cos(i / 6), 560 + 60 * math.sin(i / 6))))
    d.tick(hover_hand((900, 560)), n=3)
    d.snap("03_brushes")

    # 4) Open palm -> radial menu; point at a slice and dwell -> submenu.
    d.tick(palm_hand((640, 360)), n=20)
    assert app.menu.is_open
    center = app.menu.center.copy()
    d.snap("04_menu_open")
    target = center + np.array([0.0, -120.0])  # the top slice = "Color"
    for k in range(1, 7):
        d.tick(draw_hand(center + (target - center) * k / 6))
    d.tick(draw_hand(target), n=12)
    d.snap("05_menu_dwell")
    d.tick(draw_hand(target), n=14)
    assert app.menu.is_open and app.menu.title == "Color"
    d.snap("06_color_submenu")
    n = len(app.menu.items)
    a = -math.pi / 2 + 2 * (2 * math.pi / n)
    rose = center + 120 * np.array([math.cos(a), math.sin(a)])
    for k in range(1, 6):
        d.tick(draw_hand(target + (rose - target) * k / 5))
    d.tick(draw_hand(rose), n=3)
    d.tick(pinch_hand(rose), n=3)
    assert app.color_idx == 2 and not app.menu.is_open
    d.tick(hover_hand(rose), n=3)
    assert app.mode == Mode.HOVER

    # 5) Grab the circle and move it.
    before = app.doc.strokes[0].points.mean(axis=0).copy()
    grab_at = np.array([cx + r, cy], np.float32)
    d.tick(pinch_hand(grab_at), n=3)
    assert app.mode == Mode.GRAB
    for k in range(20):
        d.tick(pinch_hand(grab_at + (k * 4, k * 2)))
    d.snap("07_grab")
    d.tick(hover_hand(grab_at + (80, 40)), n=3)
    moved = app.doc.strokes[0].points.mean(axis=0) - before
    assert moved[0] > 40
    app._undo()
    assert np.allclose(app.doc.strokes[0].points.mean(axis=0), before, atol=0.5)

    # 6) Two-handed pinch zoom.
    for k in range(20):
        spread = 120 + k * 8
        d.tick(pinch_hand((640 + spread, 360), "Right"), pinch_hand((640 - spread, 360), "Left"))
    assert app.mode == Mode.TRANSFORM and app.view.scale > 1.5
    d.snap("08_zoom")
    d.tick(hover_hand((640, 360)), n=3)
    app._reset_view()

    # 7) Eraser sweeps through the neon copies.
    count = len(app.doc.strokes)
    app._set_brush("eraser")
    for i in range(40):
        d.tick(draw_hand((640 + i * 6, 300)))
    d.tick(hover_hand((880, 300)), n=3)
    assert len(app.doc.strokes) < count
    app._undo()
    assert len(app.doc.strokes) == count

    # 8) Camera scene + help overlay render, then save.
    app._set_scene(1)
    app.show_help = True
    d.tick(hover_hand((640, 360)), n=2)
    d.snap("09_camera_help")
    app.show_help = False
    app._set_scene(0)
    d.tick(n=2)
    app._save()
    exports = list((tmp_path / "exports").glob("maestro_*"))
    assert {p.suffix for p in exports} == {".png", ".svg"} and len(exports) == 3
    png = cv2.imread(str(next(p for p in exports if p.suffix == ".png" and "_view" not in p.name)),
                     cv2.IMREAD_UNCHANGED)
    assert png.shape[2] == 4 and png[..., 3].max() == 255 and png[..., 3].min() == 0
    d.snap("10_final")


def test_symbol_snaps_to_icon(tmp_path):
    d = Driver(tmp_path)
    app = d.app
    heart = dict(TEMPLATES)["Heart"]
    pts = (heart - heart.mean(axis=0)) / np.ptp(heart, axis=0).max() * 260 + (640, 380)
    d.stroke(pts, hold=25)
    assert app.doc.strokes[-1].shape == "Heart"
    d.snap("11_heart")


def test_slides_presenter_and_recording(tmp_path):
    d = Driver(tmp_path)
    app = d.app
    d.tick(hover_hand((640, 360)), n=3)

    # Slides: demo deck is generated, swipe changes slide, ink is per slide.
    app._set_scene(3)
    assert len(app.deck) == 4 and app.slide_idx == 0
    d.pos = np.array([640.0, 360.0])
    d.stroke([(500, 500), (700, 520)])
    assert len(app.doc.strokes) == 1
    for k in range(8):  # quick leftwards sweep with an open hand -> next slide
        d.tick(palm_hand((900 - k * 70, 380)))
    assert app.slide_idx == 1 and len(app.doc.strokes) == 0
    d.tick(hover_hand((600, 380)), n=8)
    assert app.mode == Mode.LASER
    d.snap("12_slides_laser")
    app._change_slide(-1)
    assert len(app.doc.strokes) == 1
    app._set_scene(0)
    assert len(app.doc.strokes) == 0  # main canvas is separate from slide ink

    # Presenter: a synthetic person mask; ink in front and behind.
    mask = np.zeros((180, 320), np.float32)
    cv2.ellipse(mask, (160, 120), (60, 90), 0, 0, 360, 1.0, -1)
    app._set_scene(2)
    d.tick(hover_hand((640, 360)), n=3, mask=mask)
    app._toggle_depth()
    d.tick(hover_hand((640, 360)), n=3, mask=mask)
    d.snap("13_presenter")

    # Recording
    app._toggle_record()
    assert app.recorder.active
    d.tick(hover_hand((640, 360)), n=10, mask=mask)
    for _ in range(10):
        app.recorder.write(d.out, d.t)
        d.t += 1 / 30
    app._toggle_record()
    vids = list((tmp_path / "exports").glob("maestro_rec_*.mp4"))
    assert len(vids) == 1 and vids[0].stat().st_size > 1000


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="handwriting model not trained yet")
def test_air_writing_math(tmp_path):
    d = Driver(tmp_path)
    app = d.app
    app._set_brush("write")
    x, y, gap = 300, 300, 110
    d.stroke([(x, y), (x + 70, y), (x + 25, y + 120)])                                   # 7
    x += gap
    d.stroke([(x, y + 60), (x + 70, y + 60)])                                            # +
    d.stroke([(x + 35, y + 25), (x + 35, y + 95)])
    x += gap
    d.stroke([(x + 55, y + 120), (x + 55, y), (x, y + 80), (x + 75, y + 80)])            # 4
    x += gap
    d.stroke([(x, y + 45), (x + 70, y + 45)])                                            # =
    d.stroke([(x, y + 80), (x + 70, y + 80)])
    assert app.write.reading is not None
    d.snap("14_write_preview")
    d.tick(hover_hand(d.pos), n=45)  # pause -> converted
    texts = [s.text for s in app.doc.strokes if s.is_text]
    assert texts == ["7 + 4 =", "11"], texts
    d.snap("15_write_result")
    app._undo()
    assert not any(s.is_text for s in app.doc.strokes) and len(app.doc.strokes) == 6
