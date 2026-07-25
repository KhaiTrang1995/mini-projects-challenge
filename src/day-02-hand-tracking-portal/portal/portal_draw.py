"""Portal drawing, dual-pinch effect cycle, and transition flash."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def average_side_length(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    sides = []
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        sides.append(float(np.hypot(b[0] - a[0], b[1] - a[1])))
    return float(sum(sides) / max(len(sides), 1))


class DualPinchCycler:
    """
    Advance effect index when BOTH hands pinch (thumb + index).

    Fires once on dual-pinch; re-arms after both hands release.
    """

    def __init__(self, cooldown_frames: int = 8):
        self.cooldown_frames = cooldown_frames
        self._armed = True
        self._cooldown = 0
        self.both_pinching = False

    def update(self, left_pinching: bool, right_pinching: bool) -> bool:
        if self._cooldown > 0:
            self._cooldown -= 1

        dual = left_pinching and right_pinching
        released = not left_pinching and not right_pinching

        fired = False
        if self._armed and self._cooldown == 0 and dual:
            self._armed = False
            self.both_pinching = True
            self._cooldown = self.cooldown_frames
            fired = True
        elif not self._armed and released:
            self._armed = True
            self.both_pinching = False
            self._cooldown = 0
        elif dual:
            self.both_pinching = True
        else:
            self.both_pinching = False

        return fired

    def reset(self) -> None:
        self._armed = True
        self._cooldown = 0
        self.both_pinching = False


class TransitionFlash:
    """Short full-frame flash when the active effect changes."""

    def __init__(self, duration_frames: int = 10):
        self.duration_frames = max(1, duration_frames)
        self._remaining = 0
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        self._remaining = self.duration_frames

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if not self._running:
            return frame

        progress = self._remaining / self.duration_frames
        self._remaining -= 1
        if self._remaining <= 0:
            self._running = False
            self._remaining = 0

        height, width = frame.shape[:2]
        if progress > 0.45:
            k = (progress - 0.45) / 0.55
            flash = np.full_like(frame, 255)
            alpha = 0.15 + 0.55 * k
            out = cv2.addWeighted(frame, 1.0 - alpha, flash, alpha, 0)
            overlay = out.copy()
            cv2.circle(
                overlay,
                (width // 2, height // 2),
                int(min(width, height) * (0.25 + 0.35 * (1 - k))),
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            return cv2.addWeighted(overlay, 0.35 * k, out, 1.0 - 0.35 * k, 0)

        k = progress / 0.45
        tint = np.full_like(frame, (40, 180, 255))
        return cv2.addWeighted(frame, 1.0 - 0.25 * k, tint, 0.25 * k, 0)


def _points_to_int32(points: list[tuple[float, float]]) -> np.ndarray:
    arr = np.array(
        [[int(round(x)), int(round(y))] for x, y in points],
        dtype=np.int32,
    )
    return arr.reshape(-1, 1, 2)


def paint_effect_in_quad(
    frame: np.ndarray,
    quad_points: list[tuple[float, float]],
    effect_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply effect_fn only inside the quad (ROI + soft mask blend)."""
    frame_h, frame_w = frame.shape[:2]
    poly = _points_to_int32(quad_points)

    x, y, box_w, box_h = cv2.boundingRect(poly)
    pad = 2
    x0 = max(x - pad, 0)
    y0 = max(y - pad, 0)
    x1 = min(x + box_w + pad, frame_w)
    y1 = min(y + box_h + pad, frame_h)
    box_w, box_h = x1 - x0, y1 - y0
    if box_w <= 2 or box_h <= 2:
        return frame

    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    mask_roi = mask[y0:y1, x0:x1]
    region = frame[y0:y1, x0:x1]
    if region.size == 0:
        return frame

    effected = effect_fn(region)
    if effected.shape[:2] != region.shape[:2]:
        effected = cv2.resize(effected, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
    if effected.dtype != np.uint8:
        effected = np.clip(effected, 0, 255).astype(np.uint8)

    alpha = (mask_roi.astype(np.float32) / 255.0)[..., None]
    blended = (
        effected.astype(np.float32) * alpha
        + region.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)
    frame[y0:y1, x0:x1] = blended
    return frame


def draw_portal(
    frame: np.ndarray,
    points: list[tuple[float, float]],
    effect_fn: Callable[[np.ndarray], np.ndarray],
    *,
    border_color: tuple[int, int, int] = (255, 255, 255),
    corner_color: tuple[int, int, int] = (80, 200, 255),
    is_active: bool = True,
) -> np.ndarray:
    """Paint effect inside the quad and draw outline + corner dots."""
    if len(points) != 4:
        return frame

    if is_active:
        paint_effect_in_quad(frame, points, effect_fn)

    poly = _points_to_int32(points)
    thickness = 2 if is_active else 1
    color = border_color if is_active else (160, 160, 160)
    cv2.polylines(
        frame, [poly], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA
    )

    for x, y in points:
        cv2.circle(frame, (int(round(x)), int(round(y))), 6, corner_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(
            frame,
            (int(round(x)), int(round(y))),
            8,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )

    return frame
