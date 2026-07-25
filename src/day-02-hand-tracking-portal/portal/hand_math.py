"""Landmark indices and geometry helpers for portal corners / pinch."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# MediaPipe hand landmark indices
LM_WRIST = 0
LM_THUMB_MCP, LM_THUMB_IP, LM_THUMB_TIP = 2, 3, 4
LM_INDEX_MCP, LM_INDEX_PIP, LM_INDEX_TIP = 5, 6, 8
LM_MIDDLE_MCP, LM_MIDDLE_PIP, LM_MIDDLE_TIP = 9, 10, 12
LM_RING_MCP, LM_RING_PIP, LM_RING_TIP = 13, 14, 16
LM_PINKY_MCP, LM_PINKY_PIP, LM_PINKY_TIP = 17, 18, 20


def landmark_to_pixel(hand: Any, index: int, frame_w: int, frame_h: int) -> tuple[float, float]:
    point = hand.landmark[index]
    return (point.x * frame_w, point.y * frame_h)


def _pixel_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _landmark_distance(hand: Any, i: int, j: int, frame_w: int, frame_h: int) -> float:
    return _pixel_distance(
        landmark_to_pixel(hand, i, frame_w, frame_h),
        landmark_to_pixel(hand, j, frame_w, frame_h),
    )


def finger_extension_flags(hand: Any, frame_w: int, frame_h: int) -> dict[str, bool]:
    def tip_open(tip: int, pip: int) -> bool:
        return _landmark_distance(hand, tip, LM_WRIST, frame_w, frame_h) > (
            _landmark_distance(hand, pip, LM_WRIST, frame_w, frame_h) * 1.12
        )

    thumb_open = _landmark_distance(hand, LM_THUMB_TIP, LM_PINKY_MCP, frame_w, frame_h) > (
        _landmark_distance(hand, LM_THUMB_IP, LM_PINKY_MCP, frame_w, frame_h) * 1.08
    )
    return {
        "thumb": thumb_open,
        "index": tip_open(LM_INDEX_TIP, LM_INDEX_PIP),
        "middle": tip_open(LM_MIDDLE_TIP, LM_MIDDLE_PIP),
        "ring": tip_open(LM_RING_TIP, LM_RING_PIP),
        "pinky": tip_open(LM_PINKY_TIP, LM_PINKY_PIP),
    }


def pinch_pixel_distance(hand: Any, frame_w: int, frame_h: int) -> float:
    return _landmark_distance(hand, LM_THUMB_TIP, LM_INDEX_TIP, frame_w, frame_h)


def is_pinching(
    hand: Any,
    frame_w: int,
    frame_h: int,
    *,
    max_ratio: float = 0.07,
    min_hand_span: float = 40.0,
) -> bool:
    """True when thumb tip + index tip are squeezed together."""
    span = max(
        _landmark_distance(hand, LM_WRIST, LM_MIDDLE_MCP, frame_w, frame_h),
        _landmark_distance(hand, LM_INDEX_MCP, LM_PINKY_MCP, frame_w, frame_h),
        min_hand_span,
    )
    hand_thresh = span * 0.42
    frame_thresh = max(frame_w, frame_h) * max_ratio
    threshold = max(min(hand_thresh, frame_thresh), span * 0.22)
    return pinch_pixel_distance(hand, frame_w, frame_h) < threshold


def order_points_clockwise(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    if len(points) != 4:
        return points
    arr = np.array(points, dtype=np.float64)
    center_x, center_y = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center_y, arr[:, 0] - center_x)
    order = np.argsort(angles)
    return [tuple(arr[i]) for i in order]


def portal_corners_from_hands(
    left_hand: Any,
    right_hand: Any,
    frame_w: int,
    frame_h: int,
) -> list[tuple[float, float]]:
    """
    Four corners: left index, left thumb, right index, right thumb.
    Ordered clockwise so fillPoly never bowties.
    """
    points = [
        landmark_to_pixel(left_hand, LM_INDEX_TIP, frame_w, frame_h),
        landmark_to_pixel(left_hand, LM_THUMB_TIP, frame_w, frame_h),
        landmark_to_pixel(right_hand, LM_INDEX_TIP, frame_w, frame_h),
        landmark_to_pixel(right_hand, LM_THUMB_TIP, frame_w, frame_h),
    ]
    return order_points_clockwise(points)


def quad_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    pts = np.array(points, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def is_valid_portal_quad(
    points: list[tuple[float, float]],
    frame_w: int,
    frame_h: int,
    *,
    min_area_ratio: float = 0.012,
    min_side: float = 28.0,
) -> bool:
    if len(points) != 4:
        return False
    if quad_area(points) < frame_w * frame_h * min_area_ratio:
        return False
    for i in range(4):
        a, b = points[i], points[(i + 1) % 4]
        if _pixel_distance(a, b) < min_side:
            return False
    return True


class CornerSmoother:
    """Exponential smoothing for portal corners (reduces jitter)."""

    def __init__(self, alpha: float = 0.42):
        self.alpha = alpha
        self._previous: list[tuple[float, float]] | None = None

    def reset(self) -> None:
        self._previous = None

    def update(self, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if self._previous is None or len(self._previous) != len(points):
            self._previous = list(points)
            return list(points)

        remaining = list(range(len(points)))
        matched: list[tuple[float, float]] = []
        for prev in self._previous:
            best_j, best_d = remaining[0], float("inf")
            for j in remaining:
                d = _pixel_distance(prev, points[j])
                if d < best_d:
                    best_d, best_j = d, j
            matched.append(points[best_j])
            remaining.remove(best_j)

        alpha = self.alpha
        smoothed: list[tuple[float, float]] = []
        for i, (nx, ny) in enumerate(matched):
            px, py = self._previous[i]
            smoothed.append((px * (1 - alpha) + nx * alpha, py * (1 - alpha) + ny * alpha))
        self._previous = smoothed
        return order_points_clockwise(smoothed)
