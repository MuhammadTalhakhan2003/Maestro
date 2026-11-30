import math

import numpy as np
import pytest

from maestro.document import AddStrokes, ClearAll, Document, MoveStrokes, RemoveStrokes, Stroke
from maestro.filters import OneEuroFilter
from maestro.geometry import View, chaikin, symmetric_copies
from maestro.gestures import Gesture, GestureEngine, classify
from maestro.shapes import recognize

from .synthetic import draw_hand, fist_hand, hover_hand, palm_hand, pinch_hand

RNG = np.random.default_rng(0)


def _noisy(pts, sigma=2.0):
    return (np.asarray(pts, np.float32) + RNG.normal(0, sigma, (len(pts), 2))).astype(np.float32)


# ---------------------------------------------------------------- filters
def test_one_euro_reduces_jitter_but_follows_motion():
    f = OneEuroFilter()
    raw = 100 + RNG.normal(0, 3, (120, 2))
    out = np.array([f(p, i / 30) for i, p in enumerate(raw)])
    assert out[30:].std(axis=0).max() < raw[30:].std(axis=0).max() * 0.5

    f.reset()
    pos = [f(np.array([i * 20.0, 0.0]), i / 30) for i in range(60)]
    assert abs(pos[-1][0] - 59 * 20.0) < 60  # little lag on fast motion


# ---------------------------------------------------------------- gestures
@pytest.mark.parametrize("hand,expected", [
    (draw_hand((300, 300)), Gesture.DRAW),
    (hover_hand((300, 300)), Gesture.HOVER),
    (palm_hand((300, 300)), Gesture.PALM),
    (fist_hand((300, 300)), Gesture.FIST),
    (pinch_hand((300, 300)), Gesture.PINCH),
])
def test_classify(hand, expected):
    assert classify(hand)[0] == expected


def test_classify_is_rotation_invariant():
    h = draw_hand((0, 0))
    a = math.radians(70)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    h.pts = h.pts @ r.T + 400
    assert classify(h)[0] == Gesture.DRAW


def test_engine_debounces():
    eng = GestureEngine(hold_frames=2)
    r1 = eng.update([draw_hand((300, 300))], 0.0)[0]
    assert r1.gesture == Gesture.NONE and r1.raw == Gesture.DRAW
    r2 = eng.update([draw_hand((302, 300))], 1 / 30)[0]
    assert r2.gesture == Gesture.DRAW and r2.started(Gesture.DRAW)


# ---------------------------------------------------------------- shapes
def test_recognize_circle():
    t = np.linspace(0, 2 * math.pi * 0.97, 80)
    pts = _noisy(np.stack([300 + 120 * np.cos(t), 300 + 120 * np.sin(t)], 1))
    m = recognize(pts)
    assert m is not None and m.name == "Circle"


def test_recognize_ellipse():
    t = np.linspace(0, 2 * math.pi * 0.97, 80)
    pts = _noisy(np.stack([300 + 180 * np.cos(t), 300 + 80 * np.sin(t)], 1))
    assert recognize(pts).name == "Ellipse"


def _poly_path(corners, per_edge=20):
    corners = np.asarray(corners, np.float32)
    segs = [np.linspace(corners[i], corners[(i + 1) % len(corners)], per_edge, endpoint=False)
            for i in range(len(corners))]
    return np.vstack(segs + [corners[:1] + 4])


def test_recognize_rectangle_and_snaps_axis():
    m = recognize(_noisy(_poly_path([(100, 100), (400, 104), (398, 300), (102, 296)])))
    assert m is not None and m.name == "Rectangle"
    edge = m.points[1] - m.points[0]
    assert min(abs(edge[0]), abs(edge[1])) < 1.0  # axis aligned


def test_recognize_triangle():
    m = recognize(_noisy(_poly_path([(200, 80), (360, 340), (40, 340)])))
    assert m is not None and m.name == "Triangle"


def test_recognize_line():
    pts = _noisy(np.linspace((50, 50), (450, 250), 40), 1.5)
    assert recognize(pts).name == "Line"


def test_scribble_is_not_a_shape():
    t = np.linspace(0, 6 * math.pi, 120)
    pts = np.stack([100 + t * 20, 200 + 60 * np.sin(t * 1.7)], 1).astype(np.float32)
    assert recognize(pts) is None


# ---------------------------------------------------------------- geometry
def test_view_roundtrip_and_pinch_zoom():
    v = View()
    v.pinch((100, 100), (200, 100), (50, 100), (250, 100))
    assert v.scale == pytest.approx(2.0)
    p = np.array([[123.0, 456.0]])
    assert np.allclose(v.to_world(v.to_screen(p)), p, atol=1e-3)
    v.pan(10, -5)
    assert np.allclose(v.to_world(v.to_screen(p)), p, atol=1e-3)


def test_view_clamps_scale():
    v = View()
    for _ in range(20):
        v.pinch((0, 0), (10, 0), (0, 0), (40, 0))
    assert v.scale == pytest.approx(View.MAX_SCALE)


def test_symmetry_copies():
    pts = np.array([[110, 100], [120, 100]], np.float32)
    assert len(symmetric_copies(pts, (100, 100), 8, True)) == 16
    m = symmetric_copies(pts, (100, 100), 1, True)[1]
    assert np.allclose(m[:, 0], [90, 80])


def test_chaikin_keeps_endpoints():
    pts = np.array([[0, 0], [10, 10], [20, 0]], np.float32)
    p, w = chaikin(pts, np.ones(3, np.float32), 2)
    assert np.allclose(p[0], pts[0]) and np.allclose(p[-1], pts[-1]) and len(p) == len(w)


# ---------------------------------------------------------------- document
def _stroke(x, group=1):
    pts = np.array([[x, 0], [x + 10, 0]], np.float32)
    return Stroke(pts, np.full(2, 4, np.float32), (255, 255, 255), "ink", group)


def test_undo_redo_add_remove_move_clear():
    d = Document()
    a, b, c = _stroke(0), _stroke(100), _stroke(200)
    d.execute(AddStrokes([a, b, c]))
    removed = [d.remove_live(b)]
    d.execute(RemoveStrokes(removed), already_applied=True)
    assert d.strokes == [a, c]
    d.undo()
    assert d.strokes == [a, b, c]
    d.redo()
    assert d.strokes == [a, c]

    d.execute(MoveStrokes([a.id], (5, 5)))
    assert np.allclose(a.points[0], (5, 5))
    d.undo()
    assert np.allclose(a.points[0], (0, 0))

    d.execute(ClearAll(d.strokes))
    assert d.strokes == []
    d.undo()
    assert d.strokes == [a, c]


def test_hit_test():
    d = Document()
    s = _stroke(0)
    d.execute(AddStrokes([s]))
    assert d.hit_test((5, 3), 2) is s
    assert d.hit_test((5, 30), 2) is None
