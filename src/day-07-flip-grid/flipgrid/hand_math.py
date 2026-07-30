"""
Chỉ số landmark và mấy phép tính hình học cần cho lưới lật.

Rút gọn từ day 02: ở đây không cần dựng khung tứ giác từ hai tay nữa, chỉ cần
biết BÀN TAY ĐANG Ở ĐÂU trên khung hình — tức là một nhúm điểm để quét qua lưới.
"""

from __future__ import annotations

import math
from typing import Any

# MediaPipe hand landmark indices
LM_WRIST = 0
LM_THUMB_MCP, LM_THUMB_IP, LM_THUMB_TIP = 2, 3, 4
LM_INDEX_MCP, LM_INDEX_PIP, LM_INDEX_TIP = 5, 6, 8
LM_MIDDLE_MCP, LM_MIDDLE_PIP, LM_MIDDLE_TIP = 9, 10, 12
LM_RING_MCP, LM_RING_PIP, LM_RING_TIP = 13, 14, 16
LM_PINKY_MCP, LM_PINKY_PIP, LM_PINKY_TIP = 17, 18, 20

FINGERTIPS = (LM_THUMB_TIP, LM_INDEX_TIP, LM_MIDDLE_TIP, LM_RING_TIP, LM_PINKY_TIP)
PALM_POINTS = (LM_WRIST, LM_INDEX_MCP, LM_MIDDLE_MCP, LM_RING_MCP, LM_PINKY_MCP)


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


def palm_center(hand: Any, frame_w: int, frame_h: int) -> tuple[float, float]:
    """Tâm lòng bàn tay = trung bình cổ tay + 4 khớp ngón."""
    xs = 0.0
    ys = 0.0
    for i in PALM_POINTS:
        x, y = landmark_to_pixel(hand, i, frame_w, frame_h)
        xs += x
        ys += y
    n = len(PALM_POINTS)
    return (xs / n, ys / n)


def hand_span(hand: Any, frame_w: int, frame_h: int) -> float:
    """
    Bề ngang bàn tay tính bằng pixel — dùng để suy ra bán kính quét.

    Đưa tay lại gần camera thì span lớn, vệt quét rộng ra theo; lùi xa thì hẹp
    lại. Nhờ vậy cảm giác "chạm" giữ nguyên dù đứng gần hay xa.
    """
    return max(
        _landmark_distance(hand, LM_WRIST, LM_MIDDLE_MCP, frame_w, frame_h),
        _landmark_distance(hand, LM_INDEX_MCP, LM_PINKY_MCP, frame_w, frame_h),
        30.0,
    )


def finger_extension_flags(hand: Any, frame_w: int, frame_h: int) -> dict[str, bool]:
    """
    Từng ngón đang duỗi hay đang gập — copy nguyên cách đo của day 02.

    So khoảng cách TỚI CỔ TAY chứ không so toạ độ y: ngón duỗi thì đầu ngón xa
    cổ tay hơn khớp giữa. Nhờ vậy vẫn đúng khi bàn tay nghiêng hay chúc xuống,
    còn so theo y thì quay tay ngang một cái là sai hết.
    """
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


def extended_finger_count(hand: Any, frame_w: int, frame_h: int) -> int:
    return sum(finger_extension_flags(hand, frame_w, frame_h).values())


def is_open_palm(hand: Any, frame_w: int, frame_h: int, *, need: int = 5) -> bool:
    """Bàn tay xoè: mặc định đòi đủ cả 5 ngón duỗi."""
    return extended_finger_count(hand, frame_w, frame_h) >= need


class MotionTracker:
    """
    Đo tốc độ bàn tay, tính bằng pixel mỗi giây.

    Khoá theo nhãn tay ("Left"/"Right") của MediaPipe chứ không theo thứ tự
    trong danh sách — thứ tự đổi chỗ giữa các khung là chuyện thường, khoá theo
    thứ tự thì mỗi lần đổi chỗ lại sinh ra một cú nhảy tốc độ giả.

    Tốc độ được làm mượt bằng trung bình trượt; đo thô thì bàn tay giữ nguyên
    một chỗ vẫn nhấp nháy quanh ngưỡng do landmark rung, làm lưới lật lấm tấm.
    """

    def __init__(self, smoothing: float = 0.55, forget_seconds: float = 0.5):
        self.smoothing = min(max(smoothing, 0.0), 0.99)
        self.forget_seconds = forget_seconds
        self._last: dict[str, tuple[float, float, float]] = {}
        self._speed: dict[str, float] = {}

    def reset(self) -> None:
        self._last.clear()
        self._speed.clear()

    def update(self, label: str, point: tuple[float, float], now: float) -> float:
        px, py = point
        previous = self._last.get(label)
        self._last[label] = (px, py, now)

        if previous is None:
            self._speed[label] = 0.0
            return 0.0

        ox, oy, ot = previous
        dt = now - ot
        if dt <= 0.0:
            return self._speed.get(label, 0.0)
        if dt > self.forget_seconds:
            # Mất dấu tay một lúc rồi thấy lại: khoảng nhảy lớn kia không phải
            # chuyển động thật, bỏ đi chứ đừng tính thành tốc độ.
            self._speed[label] = 0.0
            return 0.0

        raw = math.hypot(px - ox, py - oy) / dt
        a = self.smoothing
        smoothed = self._speed.get(label, raw) * a + raw * (1.0 - a)
        self._speed[label] = smoothed
        return smoothed

    def speed_of(self, label: str) -> float:
        return self._speed.get(label, 0.0)


def hand_pixels(hand: Any, frame_w: int, frame_h: int) -> list[tuple[int, int]]:
    """Cả 21 landmark quy về pixel, giữ nguyên thứ tự để nối xương được."""
    return [
        (int(round(hand.landmark[i].x * frame_w)),
         int(round(hand.landmark[i].y * frame_h)))
        for i in range(len(hand.landmark))
    ]


def brush_points(hand: Any, frame_w: int, frame_h: int) -> list[tuple[float, float]]:
    """
    Các điểm dùng làm "cọ" quét lên lưới: 5 đầu ngón + tâm lòng bàn tay.

    Chỉ lấy mỗi tâm bàn tay thì xoè ngón ra cũng như nắm lại, quét y hệt nhau.
    Thêm đầu ngón vào thì bàn tay xoè quét rộng hơn nắm đấm — đúng như mắt
    người trông đợi.
    """
    points = [landmark_to_pixel(hand, i, frame_w, frame_h) for i in FINGERTIPS]
    points.append(palm_center(hand, frame_w, frame_h))
    return points


# Ghi chú: bản trước có `is_pinching` + `PinchLatch` kế thừa từ day 02, dùng để
# chụm tay bắn sóng lật cả màn hình. Đã bỏ — hiệu ứng chỉ còn quanh bàn tay,
# nên không còn chỗ nào gọi tới. Cần lại thì lấy nguyên trong
# `src/day-02-hand-tracking-portal/portal/hand_math.py`.
