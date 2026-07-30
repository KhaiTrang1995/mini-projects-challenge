"""
Day 07 — Flip Grid

Xoè cả bàn tay rồi đưa qua lại trước camera: các ô NGAY QUANH BÀN TAY tách ra
và lật TẠI CHỖ, rồi tự lật về sau nửa giây.

Mặt sau của ô là chính ô đó soi ngược — cùng cảnh, cùng vị trí, chỉ nhìn từ
phía bên kia. Không đổi màu, không đổi cảnh, không đụng tới phần màn hình còn
lại.

Clone từ day 02 (Hand Tracking Portal): giữ lại nguyên bộ bám tay MediaPipe và
cách đếm ngón duỗi, bỏ phần dựng khung tứ giác từ hai tay. Lật ở đây là lật 2D
— co ngang theo cos — nên không cần ma trận 3D nào cả.

Phím:
  q / Esc  — thoát
  [ / ]    — ô to / nhỏ hơn (64px → 18px, luôn vuông)
  r        — trả mọi ô về mặt gốc ngay
  g        — chế độ soi lưới (bình thường không kẻ viền ô)
  d        — ẩn/hiện khung xương bàn tay
"""

from __future__ import annotations

import time

import cv2

from flipgrid import (
    SKELETON_EDGES,
    FlipGrid,
    MotionTracker,
    PalmCameraTracker,
    brush_points,
    compose,
    draw_hand,
    draw_hud,
    extended_finger_count,
    hand_pixels,
    hand_span,
    palm_center,
)

# Bán kính cọ quét = bề ngang bàn tay × hệ số này. Xem hand_math.hand_span.
# Để 0.85 thì quầng lật chỉ nhỉnh hơn bàn tay một chút — đúng nghĩa "lật quanh
# bàn tay". Tăng lên quá 1.5 là vệt tay bắt đầu loang ra cả màn hình.
BRUSH_SPAN_FACTOR = 0.85

# Phải xoè đủ mấy ngón mới quét được. Đặt 5 = bàn tay mở hẳn.
NEED_FINGERS = 5

# Phải di chuyển nhanh hơn ngần này mới lật. Tính theo BỀ NGANG BÀN TAY mỗi
# giây chứ không theo pixel: đứng gần camera thì bàn tay to, cùng một cú vẫy
# sinh ra nhiều pixel hơn hẳn. Lấy pixel làm ngưỡng thì đứng gần quét nhẹ cũng
# ăn, còn đứng xa vẫy gãy tay vẫn không ăn.
MOVE_SPAN_PER_SEC = 1.6

# Cỡ ô tính bằng PIXEL, không phải số cột/hàng — có vậy ô mới ra vuông trên mọi
# khung hình. Xem FlipGrid.reshape_square.
TILE_SIZES = [64, 48, 38, 30, 24, 18]
DEFAULT_TILE = 2      # 38px — trên khung 1280x720 ra lưới 34x19


def main() -> None:
    tracker = PalmCameraTracker(
        max_hands=2,
        min_detection_confidence=0.6,
        min_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        tracker.close()
        raise RuntimeError("Không mở được camera. Kiểm tra chỉ số camera / quyền truy cập.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ok, frame = capture.read()
    if not ok:
        tracker.close()
        capture.release()
        raise RuntimeError("Camera mở được nhưng không đọc được khung hình nào.")
    frame_h, frame_w = frame.shape[:2]

    tile_index = DEFAULT_TILE
    grid = FlipGrid(frame_w, frame_h)
    grid.reshape_square(frame_w, frame_h, TILE_SIZES[tile_index])

    motion = MotionTracker()
    show_all_seams = False
    show_hand = True

    window_title = "Day 07 — Flip Grid"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    last_t = time.perf_counter()
    fps_smooth = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]
            if (frame_w, frame_h) != (grid.frame_w, grid.frame_h):
                grid.reshape_square(frame_w, frame_h, grid.tile_px)

            now = time.perf_counter()
            dt = min(0.10, now - last_t)   # chặn trần: cửa sổ bị kéo/đóng băng
            last_t = now                   # thì dt vọt lên, lưới lật giật cục
            fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt if dt > 0 else 0.0)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = tracker.detect_rgb(rgb)

            # Ba điều kiện phải đủ CẢ BA thì ô mới lật: thấy tay, tay xoè đủ
            # ngón, và tay đang di chuyển. Thiếu điều kiện chuyển động thì chỉ
            # cần giơ tay đứng im là lưới đã lật lấm tấm rồi.
            skeletons: list[tuple[list[tuple[int, int]], bool]] = []  # (điểm, đủ điều kiện)
            sweep_points: list[tuple[float, float]] = []  # tay đủ điều kiện quét
            brush_radius = 0.0
            best_fingers = 0
            best_speed_ratio = 0.0

            for index, (hand, label) in enumerate(detections):
                span = hand_span(hand, frame_w, frame_h)
                centre = palm_center(hand, frame_w, frame_h)
                key = label if label in ("Left", "Right") else f"hand{index}"
                speed = motion.update(key, centre, now)
                speed_ratio = speed / max(1.0, span)

                fingers = extended_finger_count(hand, frame_w, frame_h)
                best_fingers = max(best_fingers, fingers)
                best_speed_ratio = max(best_speed_ratio, speed_ratio)

                brush_radius = max(brush_radius, span * BRUSH_SPAN_FACTOR)
                armed = fingers >= NEED_FINGERS and speed_ratio >= MOVE_SPAN_PER_SEC
                if armed:
                    sweep_points.extend(brush_points(hand, frame_w, frame_h))
                skeletons.append((hand_pixels(hand, frame_w, frame_h), armed))

            if not detections:
                motion.reset()

            fired = 0
            if sweep_points:
                fired = grid.touch(sweep_points, brush_radius)

            grid.update(dt)

            out = compose(frame, grid, show_all_seams=show_all_seams)

            if show_hand:
                for pixels, armed in skeletons:
                    draw_hand(out, pixels, SKELETON_EDGES, armed=armed)

            # Nói thẳng ĐANG THIẾU ĐIỀU KIỆN NÀO. Không có dòng này thì người
            # dùng vẫy mãi không thấy gì mà chẳng biết tại sao — chỉ tưởng hỏng.
            if not detections:
                status = "đưa tay lên trước camera…"
                status_color = (170, 170, 170)
            elif best_fingers < NEED_FINGERS:
                status = f"xoè cả bàn tay ra ({best_fingers}/{NEED_FINGERS} ngón)"
                status_color = (90, 210, 255)
            elif best_speed_ratio < MOVE_SPAN_PER_SEC:
                status = "đưa tay qua lại để quét"
                status_color = (90, 210, 255)
            elif fired:
                status = f"đang lật {fired} ô quanh bàn tay"
                status_color = (255, 215, 90)
            else:
                status = "quét tiếp"
                status_color = (255, 215, 90)

            draw_hud(out, [
                ("Flip Grid  ·  lật tại chỗ", 0.58, (255, 255, 255)),
                (status, 0.50, status_color),
                (f"ô {grid.tile_px}px  ·  lưới {grid.cols}x{grid.rows}"
                 f"  ·  đang lật {grid.busy_count}"
                 f"  ·  tốc độ {best_speed_ratio:4.1f}/{MOVE_SPAN_PER_SEC:.1f}"
                 f"  ·  {fps_smooth:4.1f} fps", 0.42, (200, 200, 200)),
                ("[/] cỡ ô   r reset   g soi lưới", 0.42, (170, 170, 170)),
                ("d ẩn/hiện khung xương   q thoát", 0.42, (170, 170, 170)),
            ])

            cv2.imshow(window_title, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("["):
                tile_index = max(0, tile_index - 1)
                grid.reshape_square(frame_w, frame_h, TILE_SIZES[tile_index])
            elif key == ord("]"):
                tile_index = min(len(TILE_SIZES) - 1, tile_index + 1)
                grid.reshape_square(frame_w, frame_h, TILE_SIZES[tile_index])
            elif key == ord("r"):
                grid.reset()
            elif key == ord("g"):
                show_all_seams = not show_all_seams
            elif key == ord("d"):
                show_hand = not show_hand   # tắt đi khi muốn quay video sạch
    finally:
        tracker.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("[day-07] Flip Grid — MediaPipe Tasks + OpenCV")
    main()
