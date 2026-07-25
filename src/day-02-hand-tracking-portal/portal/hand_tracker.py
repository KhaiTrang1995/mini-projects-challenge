"""
MediaPipe Hands via Tasks API (HandLandmarker).

Downloads hand_landmarker.task once and runs VIDEO-mode detection.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

# Skeleton edges for debug drawing (MediaPipe 21 points)
SKELETON_EDGES: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_FILE_NAME = "hand_landmarker.task"


def get_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / MODEL_FILE_NAME


def ensure_model_file(path: Path | None = None) -> Path:
    path = path or get_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path

    print(f"[hand_tracker] Downloading model → {path}")
    print(f"[hand_tracker] {MODEL_DOWNLOAD_URL}")
    tmp = path.with_suffix(".task.download")
    try:
        urllib.request.urlretrieve(MODEL_DOWNLOAD_URL, tmp)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "Cannot download hand_landmarker.task. Check network or save manually:\n"
            f"  {MODEL_DOWNLOAD_URL}\n"
            f"  → {path}"
        ) from None
    print("[hand_tracker] Model ready.")
    return path


class HandPose:
    """One detected hand: .landmark[i].x / .y (normalized)."""

    def __init__(self, landmarks: list[Any]):
        self.landmark = landmarks


class PalmCameraTracker:
    """VIDEO-mode MediaPipe HandLandmarker wrapper."""

    def __init__(
        self,
        *,
        max_hands: int = 2,
        min_detection_confidence: float = 0.65,
        min_presence_confidence: float = 0.65,
        min_tracking_confidence: float = 0.65,
        model_path: Path | None = None,
    ):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import mediapipe as mp

        self._image_cls = mp.Image
        self._image_format = mp.ImageFormat

        model_file = ensure_model_file(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_timestamp_ms = -1

    def detect_rgb(self, rgb_frame: np.ndarray) -> list[tuple[HandPose, str]]:
        """
        Detect hands on an RGB uint8 frame.

        Returns list of (HandPose, handedness) where handedness is MediaPipe's
        raw "Left" / "Right" (camera view, before mirror swap).
        """
        if rgb_frame.dtype != np.uint8:
            rgb_frame = rgb_frame.astype(np.uint8)
        if not rgb_frame.flags["C_CONTIGUOUS"]:
            rgb_frame = np.ascontiguousarray(rgb_frame)

        timestamp_ms = int((time.perf_counter() - self._t0) * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        mp_image = self._image_cls(image_format=self._image_format.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        detections: list[tuple[HandPose, str]] = []
        if not result.hand_landmarks:
            return detections

        for i, landmarks in enumerate(result.hand_landmarks):
            label = "Unknown"
            if result.handedness and i < len(result.handedness):
                categories = result.handedness[i]
                if categories:
                    label = categories[0].category_name
            detections.append((HandPose(landmarks), label))
        return detections

    def close(self) -> None:
        self._landmarker.close()
