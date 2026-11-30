"""Hand tracking on top of MediaPipe's Tasks HandLandmarker (21 landmarks per hand)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
PALM_POINTS = (0, 5, 9, 13, 17)
FINGER_TIPS = (4, 8, 12, 16, 20)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class Hand:
    label: str          # "Left" / "Right" (correct for a mirrored, selfie-style frame)
    score: float
    pts: np.ndarray     # (21, 2) pixel coordinates in the display frame
    z: np.ndarray       # (21,) relative depth, more negative = closer to the camera

    @property
    def palm_size(self) -> float:
        """Wrist -> middle-finger knuckle distance: a scale reference for the hand."""
        return max(float(np.linalg.norm(self.pts[MIDDLE_MCP] - self.pts[WRIST])), 1.0)

    @property
    def palm_center(self) -> np.ndarray:
        return self.pts[list(PALM_POINTS)].mean(axis=0)


class HandTracker:
    def __init__(self, model_path: Path | str, num_hands: int = 2, detect_width: int = 640):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Hand model not found at {model_path}")
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._detect_width = detect_width
        self._last_ts = -1
        self.latency_ms = 0.0

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[Hand]:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > self._detect_width:
            dh = round(h * self._detect_width / w)
            small = cv2.resize(frame_bgr, (self._detect_width, dh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        ts = max(int(timestamp_ms), self._last_ts + 1)  # VIDEO mode needs increasing timestamps
        self._last_ts = ts
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
        )

        hands: list[Hand] = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float32)
            z = np.array([lm.z for lm in landmarks], dtype=np.float32)
            cat = handedness[0] if handedness else None
            label = cat.category_name if cat is not None else "Right"
            score = float(cat.score) if cat is not None else 0.0
            hands.append(Hand(label, score, pts, z))

        self.latency_ms = (time.perf_counter() - t0) * 1000.0
        return hands

    def close(self) -> None:
        self._landmarker.close()


class PersonSegmenter:
    """MediaPipe selfie segmentation: per-pixel probability that a pixel belongs to a person."""

    def __init__(self, model_path: Path | str, width: int = 320):
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._width = width
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Returns a float32 mask (h, w) in [0, 1] at a reduced resolution."""
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self._width, round(h * self._width / w)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        result = self._segmenter.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        return np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)

    def close(self) -> None:
        self._segmenter.close()
