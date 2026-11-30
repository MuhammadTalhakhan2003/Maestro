"""Background capture + hand tracking (+ optional person segmentation), so the vision work
for frame N+1 overlaps rendering of frame N.

Camera reads and MediaPipe inference run in a worker thread; the UI thread always picks up
the most recent result. Old frames are dropped rather than queued, which keeps latency low.
"""
from __future__ import annotations

import threading
import time

import cv2


class CaptureWorker:
    def __init__(self, cap, tracker, size: tuple[int, int], t0: float, mirror: bool = True,
                 segmenter=None):
        self.cap = cap
        self.tracker = tracker
        self.segmenter = segmenter
        self.want_mask = False          # set by the UI thread when a scene needs segmentation
        self.size = size  # (h, w)
        self.t0 = t0
        self.mirror = mirror
        self.error: Exception | None = None
        self._cond = threading.Condition()
        self._latest: tuple | None = None  # (seq, frame, hands, timestamp, mask)
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="maestro-capture", daemon=True)

    def start(self) -> "CaptureWorker":
        self._thread.start()
        return self

    def _run(self) -> None:
        h, w = self.size
        failures = 0
        try:
            while not self._stop.is_set():
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures > 60:
                        raise RuntimeError("The camera stopped sending frames.")
                    time.sleep(0.01)
                    continue
                failures = 0
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                t = time.perf_counter()
                ts = int((t - self.t0) * 1000)
                hands = self.tracker.process(frame, ts)
                mask = None
                if self.want_mask and self.segmenter is not None:
                    mask = self.segmenter.process(frame, ts)
                with self._cond:
                    self._seq += 1
                    self._latest = (self._seq, frame, hands, t, mask)
                    self._cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI thread
            self.error = exc
            with self._cond:
                self._cond.notify_all()

    def get(self, after_seq: int, timeout: float = 0.25) -> tuple | None:
        """Wait for a result newer than after_seq; returns None on timeout."""
        with self._cond:
            self._cond.wait_for(lambda: (self._latest is not None and self._latest[0] > after_seq)
                                or self.error is not None or self._stop.is_set(), timeout=timeout)
            if self._latest is not None and self._latest[0] > after_seq:
                return self._latest
        return None

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
