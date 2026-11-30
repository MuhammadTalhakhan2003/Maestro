# Maestro — *Conduct your canvas*

Maestro is a touchless creative studio. You draw, pick tools, and move, zoom and
rotate your artwork with hand gestures. A webcam and computer vision replace the mouse.

Built with **Python · OpenCV · MediaPipe · NumPy · PyTorch**. It runs in real time (30 FPS)
on an ordinary laptop CPU.

[![Maestro demo: kaleidoscope symmetry](docs/hero.jpg)](website/assets/maestro_demo.mp4)

🌐 **Website: [maestro-gestures.vercel.app](https://maestro-gestures.vercel.app)** · ▶️ **[Watch the 84-second demo video](website/assets/maestro_demo.mp4)**. The video is scripted: the
real app is driven by synthetic hands, and a translucent hand is drawn over each frame so
viewers can see the gestures.

| Radial menu | Air writing & maths | Present with your hands |
|---|---|---|
| ![Radial menu](docs/menu.jpg) | ![Air maths](docs/air_math.jpg) | ![Slides](docs/slides.jpg) |

---

## Highlights

| | Feature | How it works |
|---|---|---|
| ✍️ | **Smart ink** | Index-finger drawing, smoothed with a **One-Euro filter** so lines are steady but don't lag behind fast movement |
| 💪 | **Air pressure** | Push your hand toward the camera to draw a thicker line. Uses the apparent palm size as a depth cue |
| ⭕ | **Shape perfection** | Hold still at the end of a stroke and it becomes a perfect circle, ellipse, rectangle, triangle or line (contour analysis: `approxPolyDP`, fill ratio, circularity) |
| 🎨 | **Premium brushes** | Ink, **Neon** (glowing tube), **Calligraphy** (angled nib), **Prism** (rainbow), and a vector eraser |
| ❄️ | **Symmetry** | Mirror, Radial 6 and **Kaleido 8** (16 live copies) for mandala art |
| 🥧 | **Radial menu** | Open palm opens a frosted-glass pie menu at your fingertip. Point and hold to choose, or pinch to confirm |
| ✋ | **Grab & move** | Pinch a stroke to pick it up and move it. Pinch empty space to pan |
| 🔍 | **Two-hand zoom/rotate** | Pinch with both hands, then spread and twist, like a phone screen |
| ↩️ | **Unlimited undo/redo** | Every edit is a command on an undo/redo stack |
| 💾 | **Export** | Transparent PNG cropped to the artwork, scalable **SVG**, and a screen snapshot |
| 🎬 | **Four scenes** | *Studio* (dark board), *Camera* (draw over yourself), *Presenter*, *Slides* |

### Phase 2: the AI layer

| | Feature | How it works |
|---|---|---|
| ✍️ | **Air writing → text** | Write with the *Air Write* tool and pause. The handwriting turns into typeset text. Uses **our own CNN trained on EMNIST** (131,600 handwritten characters, 47 classes), exported to ONNX and run through OpenCV DNN |
| ➗ | **Air math solver** | Write `12 + 7 =` and Maestro writes the answer in gold. Operators are recognised geometrically, digits by the CNN, and a small safe parser evaluates the result |
| ⭐ | **Doodle → icon** | Sketch a star, heart, arrow, check mark, lightning bolt, spiral or ∞ and hold still. It becomes a clean icon (**$P point-cloud recogniser**, with "rejector" templates so circles and boxes are not mistaken for symbols) |
| 🧍 | **Presenter scene** | **Selfie segmentation** cuts you out of your room and places you on the studio board with a golden rim light. Press `G` to put the ink *behind* you, so your body hides the drawing like real AR |
| 📽️ | **Slides scene** | Images or PDFs from `slides/` become a deck. Swipe with an open hand to change slides (a dynamic gesture), raise two fingers for a laser pointer, and draw on any slide; each slide keeps its own ink |
| ⏺️ | **Recording** | `V` records the window to MP4, encoded on a background thread |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The MediaPipe hand model (`models/hand_landmarker.task`, about 8 MB) downloads
automatically on first run.

Options: `--camera 1`, `--dominant left`, `--no-pip`, `--width 1920 --height 1080`.

## Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger | Draw |
| ✌️ Index + middle | Hover (move without drawing) |
| ☝️ … hold still | Perfect the shape |
| 🖐️ Open palm (hold ½ s) | Radial menu |
| 🤏 Pinch on a stroke | Grab & move it |
| 🤏 Pinch on empty space | Pan the canvas |
| 🤏🤏 Both hands pinch | Zoom & rotate |
| ✊ Fist | Pause / close the menu |

| ✍️ Air Write tool, then pause | Handwriting becomes text; `… =` gets solved |
| 👋 Quick sideways swipe (Slides) | Next / previous slide |
| ✌️ Two fingers (Slides) | Laser pointer |

**Keyboard:** `1–6` brushes (6 = Air Write) · `[ ]` size · `N` colour · `X` symmetry ·
`Z/Y` undo/redo · `C` clear · `S` save · `V` record · `B` next scene · `G` ink in front/behind ·
`, .` previous/next slide · `M` menu · `R` reset view · `P` camera preview · `F` fullscreen ·
`H` help · `D` debug overlay · `Esc` quit

## How it works

```
 Camera ─► CaptureWorker (thread) ─► HandTracker (MediaPipe, 21 landmarks × 2 hands)
                                            │
                                            ▼
                    GestureEngine: joint-angle finger states, pinch hysteresis,
                    debouncing, One-Euro smoothing
                                            │
                                            ▼
        MaestroApp state machine ─► Document (vector strokes + undo/redo commands)
                                            │
                                            ▼
        Renderer: premultiplied RGBA layers, quarter-res neon glow, incremental live
        stroke, cached canvas, warp-while-zooming ─► UI (glass HUD, radial menu, toasts)
```

The design choices that matter most:

- **Vector document.** Strokes are stored as points in *world space*, with a separate
  view transform. That makes zoom, rotate, pan, grab & move, undo/redo and SVG export
  possible. A raster canvas could not support them.
- **Rotation-invariant gestures.** A finger counts as extended based on the angle at its
  middle joint, not "tip above knuckle", so gestures still work with a tilted hand.
  The pinch uses separate enter and exit thresholds so it doesn't flicker.
- **Real-time budget.** Capture and inference run in a background thread, in parallel
  with rendering. The live stroke is drawn incrementally, so its per-frame cost stays
  flat even with 16 symmetric copies. While you zoom, the last render is warped with
  `cv2.warpAffine`, and a sharp re-render happens when you let go.

## Project layout

```
main.py                  entry point (CLI, model download)
maestro/
  app.py                 interaction state machine, HUD, rendering orchestration
  tracker.py             MediaPipe HandLandmarker wrapper
  gestures.py            gesture classification, debouncing, smoothing
  filters.py             One-Euro filter
  geometry.py            view transform, Chaikin smoothing, symmetry
  document.py            strokes + undo/redo command pattern
  shapes.py              shape recognition / perfection
  render.py              brushes, compositing, glow, live canvas
  radial_menu.py         radial pie menu
  ui.py                  TrueType text, frosted-glass panels, toasts
  effects.py             particle sparkles
  exporter.py            PNG / SVG export
  pipeline.py            threaded capture + tracking + segmentation
  handwriting.py         glyph segmentation, EMNIST-style rasterising, CNN, operators, solver
  symbols.py             $P point-cloud doodle recogniser
  slides.py              slide deck (images / PDF) + generated demo deck
  recorder.py            threaded MP4 recording
training/
  train_emnist.py        trains the handwriting CNN, exports ONNX, writes the report
  report/                learning curves, confusion matrix, metrics.json
models/                  hand landmarker, selfie segmenter, emnist_cnn.onnx
tests/                   unit tests + end-to-end runs with synthetic hands
```

## Handwriting model

`training/train_emnist.py` trains **GlyphNet**, a compact CNN (446k parameters, three conv stages
and two dense layers), on EMNIST-Balanced: 112,800 training and 18,800 test images, 47 classes.
To prepare it for air-written input, training adds random rotation, scale, shear, shift and
stroke-thickness changes.

| Metric | Value |
|---|---|
| Test accuracy (8 epochs, CPU) | **89.47 %** (published state of the art on this split is about 91 %) |
| OpenCV DNN vs PyTorch agreement | 100 % |
| Inference | about 1 ms per character via `cv2.dnn`; the app does not need torch |

The training report is in `training/report/`: `learning_curves.png`, `confusion_matrix.png`
and `metrics.json`. The most frequent confusions are the classic look-alikes (O/0, I/1, S/5, Z/2).
Maestro resolves these with word context: a word is read either as letters or as digits.

```bash
pip install -r requirements-train.txt
python training/train_emnist.py
```

## Demo video

```bash
pip install imageio-ffmpeg
python tools/make_demo_video.py        # -> exports/maestro_demo.mp4 (about 84 s, 1280×720, H.264)
```

The script runs the real app with choreographed synthetic hands. It adds a translucent
"ghost hand" so viewers can see each gesture, and chapter captions for every feature.

## Tests

```bash
pip install pytest
python -m pytest -q
```

`tests/test_app_flow.py` runs the whole app without a camera. Scripted synthetic hands
draw a circle (which gets perfected), paint a neon kaleidoscope, use the radial menu,
grab and move a stroke, zoom with two hands, erase, undo and save.

## Roadmap

- ~~**Phase 2: AI layer**~~ done: air writing, math solver, doodle icons, presenter
  segmentation, slides with swipe and laser, recording.
- **Next:** a learned dynamic-gesture model (LSTM on landmark sequences, recorded in-app)
  to replace the rule-based swipe.
- **Phase 3: Collaboration.** Face-ID profiles and a real-time shared canvas over
  WebSockets.

## License

[MIT](LICENSE) © 2026 Muhammad Talha Khan

The bundled handwriting model was trained on [EMNIST](https://arxiv.org/abs/1702.05373)
(Cohen et al., 2017). The hand-tracking and selfie-segmentation models are Google's
MediaPipe models, which `main.py` downloads under their own licence.
