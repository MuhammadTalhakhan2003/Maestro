import math

import numpy as np
import pytest

from maestro.document import AddStrokes, Batch, Document, RemoveStrokes
from maestro.gestures import SwipeDetector
from maestro.handwriting import Glyph, detect_operator, evaluate, group_glyphs, rasterize_glyph
from maestro.render import make_text_stroke
from maestro.slides import SlideDeck
from maestro.symbols import TEMPLATES, match_symbol

RNG = np.random.default_rng(3)


def _line(a, b, n=20):
    return np.linspace(a, b, n).astype(np.float32)


def _glyph(*strokes):
    from maestro.handwriting import _box
    return Glyph(list(strokes), _box(strokes))


# ---------------------------------------------------------------- arithmetic
@pytest.mark.parametrize("expr,expected", [
    ("7+4", "11"), ("12-30", "-18"), ("2+3×4", "14"), ("9/4", "2.25"), ("8/0", "undefined"),
    ("5--3", "8"), ("+", None), ("12+", None),
])
def test_evaluate(expr, expected):
    assert evaluate(expr) == expected


# ---------------------------------------------------------------- operators
def test_detect_operators():
    lh = 100.0
    assert detect_operator(_glyph(_line((0, 50), (70, 52))), lh) == "-"
    assert detect_operator(_glyph(_line((0, 40), (70, 40)), _line((0, 75), (70, 76))), lh) == "="
    assert detect_operator(_glyph(_line((0, 50), (70, 50)), _line((35, 15), (35, 85))), lh) == "+"
    assert detect_operator(_glyph(_line((0, 0), (70, 70)), _line((0, 70), (70, 0))), lh) == "×"
    assert detect_operator(_glyph(_line((0, 100), (55, 0))), lh) == "/"
    # a "T" crosses at the end of the bar, not the middle -> not a plus
    assert detect_operator(_glyph(_line((0, 0), (70, 0)), _line((35, 0), (35, 100))), lh) is None
    # a "1" (steep) is not a slash; a curve is never an operator
    assert detect_operator(_glyph(_line((30, 0), (25, 100))), lh) is None
    t = np.linspace(0, math.pi, 30)
    assert detect_operator(_glyph(np.stack([50 * np.cos(t), 50 * np.sin(t)], 1)), lh) is None


def test_group_glyphs_merges_overlapping_strokes():
    strokes = [_line((0, 50), (70, 50)), _line((35, 15), (35, 85)),   # "+"
               _line((120, 0), (130, 100)),                            # "1"
               _line((200, 40), (270, 40)), _line((200, 75), (270, 75))]  # "="
    glyphs = group_glyphs(strokes)
    assert [len(g.strokes) for g in glyphs] == [2, 1, 2]


def test_rasterize_matches_emnist_statistics():
    img = rasterize_glyph([_line((0, 0), (0, 120)), _line((0, 0), (60, 0))])
    assert img.shape == (28, 28) and img.max() == pytest.approx(1.0)
    ys, xs = np.nonzero(img > 0.3)
    assert 20 <= ys.max() - ys.min() + 1 <= 26          # glyph fills ~23 px like EMNIST
    assert abs(np.average(np.arange(28), weights=img.sum(1)) - 13.5) < 3


# ---------------------------------------------------------------- symbols
def _wobbly(pts, scale=260):
    p = np.asarray(pts, np.float64)
    p = (p - p.mean(0)) / np.ptp(p, 0).max() * scale + 500
    return (p + RNG.normal(0, 1.5, p.shape)).astype(np.float32)


@pytest.mark.parametrize("name", sorted({n for n, _ in TEMPLATES}))
def test_symbols_recognised(name):
    tpl = next(p for n, p in TEMPLATES if n == name)
    m = match_symbol(_wobbly(tpl))
    assert m is not None and m.name == name


def test_basic_shapes_are_not_symbols():
    t = np.linspace(0, 2 * math.pi * 0.97, 80)
    for pts in (np.stack([np.cos(t), np.sin(t)], 1), np.array([(0, 0), (2, 0), (2, 1), (0, 1), (0, 0.05)]),
                np.linspace((0, 0), (1, 0.3), 30)):
        from maestro.geometry import resample
        assert match_symbol(_wobbly(resample(np.asarray(pts, np.float32), 120))) is None


# ---------------------------------------------------------------- misc
def test_swipe_detector():
    sw = SwipeDetector()
    fired = [sw.update((900 - k * 70, 400), k / 30, 1280) for k in range(8)]
    assert -1 in fired
    sw2 = SwipeDetector()
    assert not any(sw2.update((640 + k * 5, 400), k / 30, 1280) for k in range(20))  # slow drift


def test_text_item_and_batch_undo():
    d = Document()
    ink = make_text_stroke("HI", 100, 100, 50, (255, 255, 255), 1)
    assert ink.is_text and ink.font_size > 50
    (x0, y0), (x1, y1) = ink.points
    assert x1 > x0 and y0 < 100 < y1
    assert ink.distance_to(((x0 + x1) / 2, (y0 + y1) / 2)) < 0
    d.execute(AddStrokes([ink]))
    other = make_text_stroke("X", 0, 0, 20, (255, 255, 255), 2)
    removed = [d.remove_live(ink)]
    d.strokes.append(other)
    d.execute(Batch([RemoveStrokes(removed), AddStrokes([other])]), already_applied=True)
    assert d.strokes == [other]
    d.undo()
    assert d.strokes == [ink]


def test_demo_deck(tmp_path):
    deck = SlideDeck(tmp_path / "slides", (720, 1280))
    deck.load()
    assert len(deck) == 4
    x, y, w, h = deck.card_rect(0)
    assert deck.image(0).shape == (h, w, 3) and 0 < x and x + w < 1280
