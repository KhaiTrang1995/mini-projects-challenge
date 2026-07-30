"""Bảng thông tin góc trên trái — copy cách làm của day 02, đổi nội dung."""

from __future__ import annotations

import cv2


def _text_size(text: str, scale: float, thickness: int = 1) -> tuple[int, int]:
    (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return w, h + baseline


def draw_hud(frame, rows: list[tuple[str, float, tuple[int, int, int]]]) -> None:
    frame_h, frame_w = frame.shape[:2]
    pad_x, pad_y, line_gap = 14, 12, 10

    sizes = []
    max_w = 0
    total_h = pad_y * 2
    for text, scale, _ in rows:
        tw, th = _text_size(text, scale)
        sizes.append((tw, th))
        max_w = max(max_w, tw)
        total_h += th + line_gap
    total_h -= line_gap

    x0, y0 = 10, 10
    x1 = x0 + min(max_w + pad_x * 2, frame_w - 16)
    y1 = y0 + min(total_h, frame_h - 16)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (70, 75, 85), 1, cv2.LINE_AA)

    cursor_y = y0 + pad_y
    for (text, scale, color), (_tw, th) in zip(rows, sizes):
        baseline_y = cursor_y + th - 2
        cv2.putText(frame, text, (x0 + pad_x + 1, baseline_y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, text, (x0 + pad_x, baseline_y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        cursor_y += th + line_gap
