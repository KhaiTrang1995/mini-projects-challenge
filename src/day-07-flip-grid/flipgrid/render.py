"""
Vẽ lưới ô lật lên khung hình.

Toàn bộ ảo giác "tấm thẻ đang quay" nằm ở ba thứ rẻ tiền cộng lại:

  1. co ngang theo |cos(góc)| — ô hẹp dần rồi phình ra
  2. tối dần khi quay nghiêng — mặt nghiêng thì hứng ít sáng hơn
  3. một vạch sáng đúng lúc ô mỏng nhất — ánh sáng loé trên cạnh thẻ

Bỏ (2) và (3) thì trông chỉ như ô bị bóp ngang, không ra lật.
"""

from __future__ import annotations

import cv2
import numpy as np

from .grid import FlipGrid, Tile

# Màu ở đây là BGR chứ không phải RGB — OpenCV là vậy. Viết (90, 220, 255)
# tưởng là xanh lơ thì ra màu cam, trùng luôn với màu vệt tay.
BG_COLOR = (12, 14, 20)          # nền lộ ra hai bên ô khi ô co lại
EDGE_COLOR = (210, 240, 255)     # trắng ngà — vạch loé trên cạnh thẻ
HAND_ARMED = (90, 210, 255)      # cam — khung xương lúc quét được
HAND_IDLE = (120, 128, 140)      # xám — lúc chưa đủ điều kiện

# Hai màu dưới đây CHỈ dùng ở chế độ soi lưới (phím g), không vẽ khi chạy bình
# thường. Xem chú thích trong compose().
SEAM_COLOR = (70, 78, 96)        # xám — ô đang lật
FLIPPED_SEAM = (255, 215, 90)    # xanh lơ — ô đã lật


def _shade(roi: np.ndarray, factor: float) -> np.ndarray:
    if factor >= 0.995:
        return roi
    return (roi.astype(np.float32) * factor).astype(np.uint8)


def tile_face(frame: np.ndarray, tile: Tile) -> np.ndarray:
    """
    Nội dung một mặt của ô — LUÔN lấy từ chính chỗ của ô đó.

    Mặt sau là ô đó soi ngược, đúng như lật một tấm thẻ: cùng khung cảnh, cùng
    vị trí, chỉ là nhìn từ phía bên kia. Không đổi màu, không đổi cảnh.

    Bản trước lấy mặt sau từ hiệu ứng dựng trên CẢ khung hình. Cách đó có hai
    cái sai: ô lật xong thì cảnh trong ô đổi hẳn màu, và với mặt sau kiểu soi
    gương thì ô ở mép trái lại hiện nội dung của mép phải — cảnh vật nhảy chỗ.
    """
    roi = frame[tile.y:tile.y + tile.h, tile.x:tile.x + tile.w]
    return cv2.flip(roi, 1) if tile.face == 1 else roi


def draw_tile(out: np.ndarray, tile: Tile, frame: np.ndarray) -> None:
    """Vẽ một ô — đã tính cả co ngang, tối dần và vạch cạnh."""
    x, y, w, h = tile.x, tile.y, tile.w, tile.h
    if w <= 0 or h <= 0:
        return

    scale = tile.scale_x
    roi = tile_face(frame, tile)

    if scale >= 0.999:
        out[y:y + h, x:x + w] = roi
        return

    # nền tối trước, rồi dán phần đã co vào giữa
    out[y:y + h, x:x + w] = BG_COLOR

    target_w = int(round(w * scale))
    if target_w >= 1:
        squeezed = cv2.resize(roi, (target_w, h), interpolation=cv2.INTER_LINEAR)
        # càng nghiêng càng tối: 1.0 khi phẳng, 0.45 khi gần đúng cạnh
        squeezed = _shade(squeezed, 0.45 + 0.55 * scale)
        x0 = x + (w - target_w) // 2
        out[y:y + h, x0:x0 + target_w] = squeezed

    # Sát mốc quay đúng cạnh thì vẽ một vạch sáng. Đây là chi tiết bán được ảo
    # giác: mắt đọc vạch đó là cạnh tấm thẻ chứ không phải ô bị bóp méo.
    if scale < 0.22:
        cx = x + w // 2
        alpha = 1.0 - scale / 0.22
        color = tuple(int(c * alpha) for c in EDGE_COLOR)
        cv2.line(out, (cx, y + 1), (cx, y + h - 2), color, 2, cv2.LINE_AA)


def compose(
    frame: np.ndarray,
    grid: FlipGrid,
    *,
    show_all_seams: bool = False,
) -> np.ndarray:
    """
    Ghép khung hình cuối.

    Ô nào còn nguyên mặt trước và không lật thì khỏi đụng vào — nhờ vậy chi phí
    mỗi khung tỉ lệ với SỐ Ô ĐANG ĐỘNG chứ không phải tổng số ô. Lưới 20×11 mà
    chỉ vài chục ô quanh bàn tay đang lật thì gần như không tốn gì.
    """
    out = frame.copy()

    for tile in grid.active_tiles():
        draw_tile(out, tile, frame)

    # KHÔNG kẻ viền ô. Ranh giới đã tự hiện ra rồi: ô đang lật thì hở ra nền
    # tối hai bên, ô đã lật thì nội dung khác hẳn ô bên cạnh. Kẻ thêm một
    # đường màu lên trên chỉ tố cáo đây là hiệu ứng phần mềm — mắt đọc ngay ra
    # cái viền chứ không đọc ra tấm thẻ đang quay.
    #
    # `show_all_seams` (phím g) là chế độ soi lưới, để chỉnh cỡ ô cho dễ, chứ
    # không phải cách hiển thị bình thường.
    if show_all_seams:
        for tile in grid.tiles:
            color = FLIPPED_SEAM if tile.face == 1 and not tile.flipping else SEAM_COLOR
            cv2.rectangle(
                out,
                (tile.x, tile.y),
                (tile.x + tile.w - 1, tile.y + tile.h - 1),
                color,
                1,
                cv2.LINE_AA,
            )
    return out


def draw_hand(frame: np.ndarray, pixels, edges, *, armed: bool = True) -> None:
    """
    Vẽ bàn tay dạng KHUNG XƯƠNG — nối các landmark thành đốt ngón.

    Không chấm tròn to lên đầu ngón. Chấm tròn che mất chính đầu ngón tay và
    trông như một lớp giao diện dán đè lên, còn khung xương thì đọc ra ngay là
    "máy đang thấy bàn tay như thế này".

    `armed=False` nghĩa là tay chưa đủ điều kiện quét (chưa xoè đủ ngón hoặc
    đang đứng yên): vẽ xám mảnh. Nếu lúc nào cũng vẽ như nhau thì người dùng
    không đọc ra được vì sao lưới không lật.
    """
    if not pixels:
        return
    color = HAND_ARMED if armed else HAND_IDLE
    thickness = 2 if armed else 1

    for a, b in edges:
        if a < len(pixels) and b < len(pixels):
            cv2.line(frame, pixels[a], pixels[b], color, thickness, cv2.LINE_AA)
    # Khớp vẽ nhỏ thôi, đủ thấy đốt gãy ở đâu chứ không thành hạt tròn.
    for p in pixels:
        cv2.circle(frame, p, 2, color, -1, cv2.LINE_AA)
