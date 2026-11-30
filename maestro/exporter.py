"""Export: transparent PNG (cropped to the artwork), scalable SVG, and a screen snapshot."""
from __future__ import annotations

import math
import time
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np

from .document import Document
from .geometry import View
from .render import render_strokes, segment_colors, text_metrics
from .ui import SERIF_FAMILY


def _write_image(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise IOError(f"Could not encode {path.name}")
    path.write_bytes(buf.tobytes())


def _frame(doc: Document, pad: float) -> tuple[float, float, int, int]:
    x0, y0, x1, y1 = doc.bounds()
    return x0 - pad, y0 - pad, int(math.ceil(x1 - x0 + 2 * pad)), int(math.ceil(y1 - y0 + 2 * pad))


def render_transparent(doc: Document, pad: float = 32.0, max_side: int = 6000) -> np.ndarray:
    ox, oy, w, h = _frame(doc, pad)
    scale = min(1.0, max_side / max(w, h))
    W, H = max(1, int(w * scale)), max(1, int(h * scale))
    view = View()
    view.set_matrix(np.array([[scale, 0, -ox * scale], [0, scale, -oy * scale], [0, 0, 1]]))
    layers = render_strokes(doc.strokes, view, (H, W))

    a = layers.alpha.astype(np.float32) / 255.0
    premult = layers.color.astype(np.float32)
    if layers.glow is not None:
        g = layers.full_glow().astype(np.float32)
        ga = g.max(axis=2) / 255.0
        premult = premult + g * (1 - a)[..., None]
        a = a + ga * (1 - a)
    color = premult / np.maximum(a[..., None], 1e-4)
    color[a <= 1e-4] = 0
    return np.dstack([np.clip(color, 0, 255), np.clip(a * 255, 0, 255)]).astype(np.uint8)


def _hex(bgr) -> str:
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def to_svg(doc: Document, pad: float = 32.0) -> str:
    ox, oy, w, h = _frame(doc, pad)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><filter id="glow" x="-50%" y="-50%" width="200%" height="200%">'
        '<feGaussianBlur stdDeviation="6" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>',
        '<g fill="none" stroke-linecap="round" stroke-linejoin="round">',
    ]
    cap_top, baseline = text_metrics("serif")
    for s in doc.strokes:
        pts = s.points - np.array([ox, oy], np.float32)
        if s.is_text:
            y = pts[0, 1] + baseline * s.font_size
            out.append(f'<text x="{pts[0, 0]:.1f}" y="{y:.1f}" font-family="{SERIF_FAMILY}" '
                       f'font-size="{s.font_size:.1f}" fill="{_hex(s.color)}">{escape(s.text)}</text>')
            continue
        cols = segment_colors(s)
        open_tag = '<g filter="url(#glow)">' if s.brush == "neon" else "<g>"
        out.append(open_tag)
        if len(pts) == 1:
            out.append(f'<circle cx="{pts[0, 0]:.1f}" cy="{pts[0, 1]:.1f}" r="{s.widths[0] / 2:.1f}" '
                       f'fill="{_hex(cols[0])}"/>')
        elif np.ptp(s.widths) < 0.5 and (cols == cols[0]).all():
            coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            out.append(f'<polyline points="{coords}" stroke="{_hex(cols[0])}" '
                       f'stroke-width="{float(s.widths.mean()):.2f}"/>')
        else:
            for i in range(len(pts) - 1):
                wseg = (s.widths[i] + s.widths[i + 1]) / 2
                out.append(f'<line x1="{pts[i, 0]:.1f}" y1="{pts[i, 1]:.1f}" x2="{pts[i + 1, 0]:.1f}" '
                           f'y2="{pts[i + 1, 1]:.1f}" stroke="{_hex(cols[i])}" stroke-width="{wseg:.2f}"/>')
        if s.brush == "neon" and len(pts) > 1:
            core = (cols[0].astype(np.float32) * 0.3 + 255 * 0.7).astype(np.uint8)
            coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            out.append(f'<polyline points="{coords}" stroke="{_hex(core)}" '
                       f'stroke-width="{max(float(s.widths.mean()) * 0.42, 1.0):.2f}"/>')
        out.append("</g>")
    out.append("</g></svg>")
    return "\n".join(out)


def export_document(doc: Document, out_dir: Path, snapshot: np.ndarray | None = None,
                    stamp: str | None = None) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    base = out_dir / f"maestro_{stamp}"
    paths: dict[str, Path] = {}

    png = base.with_suffix(".png")
    _write_image(png, render_transparent(doc))
    paths["png"] = png

    svg = base.with_suffix(".svg")
    svg.write_text(to_svg(doc), encoding="utf-8")
    paths["svg"] = svg

    if snapshot is not None:
        view_png = out_dir / f"maestro_{stamp}_view.png"
        _write_image(view_png, snapshot)
        paths["view"] = view_png
    return paths
