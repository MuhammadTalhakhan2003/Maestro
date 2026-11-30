"""MP4 screen recording of the Maestro window, encoded on a background thread."""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np


class Recorder:
    def __init__(self) -> None:
        self.path: Path | None = None
        self.started_at = 0.0
        self.frames = 0
        self.dropped = 0
        self._queue: queue.Queue | None = None
        self._thread: threading.Thread | None = None
        self._writer = None
        self._last_t = 0.0
        self._fps = 30.0

    @property
    def active(self) -> bool:
        return self._thread is not None

    def start(self, out_dir: Path, size: tuple[int, int], fps: float, now: float) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / f"maestro_rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        h, w = size
        self._fps = float(min(max(fps, 10.0), 60.0))
        self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (w, h))
        if not self._writer.isOpened():
            self._writer = None
            raise IOError("Could not start the video writer")
        self._queue = queue.Queue(maxsize=8)
        self.frames = self.dropped = 0
        self.started_at = self._last_t = now
        self._thread = threading.Thread(target=self._run, name="maestro-recorder", daemon=True)
        self._thread.start()
        return self.path

    def write(self, frame: np.ndarray, now: float) -> None:
        """Queue a frame. Frames are duplicated or skipped so playback speed matches real time."""
        if not self.active:
            return
        due = int((now - self.started_at) * self._fps) + 1 - self.frames
        for _ in range(max(0, min(due, 3))):
            try:
                self._queue.put_nowait(frame)
                self.frames += 1
            except queue.Full:
                self.dropped += 1
                break

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            self._writer.write(item)

    def stop(self) -> Path | None:
        if not self.active:
            return None
        self._queue.put(None)
        self._thread.join(timeout=10)
        self._writer.release()
        self._thread = None
        self._writer = None
        return self.path

    def elapsed(self, now: float) -> float:
        return now - self.started_at if self.active else 0.0
