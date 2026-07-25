"""
Day 02 — Hand Tracking Portal

Two hands form a square (index + thumb tips).
Active effect paints inside the quad.

Dual pinch (thumb + index on BOTH hands) → next effect + flash.

Goku cube scaffold: examples/goku_cube.example.py (tomorrow).

Controls:
  q / Esc  — quit
  n / →    — next effect
  p / ←    — previous effect
  d        — toggle skeleton debug
"""

from __future__ import annotations

import cv2

from portal import (
    EFFECT_LABELS,
    EFFECT_PIPELINE,
    LM_INDEX_TIP,
    LM_THUMB_TIP,
    SKELETON_EDGES,
    CornerSmoother,
    DualPinchCycler,
    HandPose,
    PalmCameraTracker,
    TransitionFlash,
    draw_portal,
    is_pinching,
    is_valid_portal_quad,
    landmark_to_pixel,
    portal_corners_from_hands,
)


def map_hands_to_screen(
    detections: list[tuple[HandPose, str]],
    *,
    mirrored: bool = True,
) -> tuple[HandPose | None, HandPose | None]:
    """After horizontal flip, swap MediaPipe Left/Right to match screen."""
    left_hand = None
    right_hand = None
    for hand, raw_label in detections:
        if mirrored:
            screen_label = "Right" if raw_label == "Left" else "Left"
        else:
            screen_label = raw_label
        if screen_label == "Left":
            left_hand = hand
        elif screen_label == "Right":
            right_hand = hand
    return left_hand, right_hand


def _text_size(text: str, scale: float, thickness: int = 1) -> tuple[int, int]:
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    return text_w, text_h + baseline


def draw_hud(frame, *, effect_index: int, status_text: str) -> None:
    frame_h, frame_w = frame.shape[:2]
    label = EFFECT_LABELS[effect_index % len(EFFECT_LABELS)]

    rows = [
        (f"Effect  {effect_index + 1}/{len(EFFECT_PIPELINE)}  ·  {label}", 0.58, (255, 255, 255)),
        (status_text, 0.50, (120, 230, 255)),
        ("2 hands tips = portal", 0.42, (200, 200, 200)),
        ("pinch BOTH = next effect", 0.42, (200, 200, 200)),
        ("n/p effect   d debug   q quit", 0.42, (170, 170, 170)),
    ]

    pad_x, pad_y = 14, 12
    line_gap = 10
    max_text_w = 0
    total_h = pad_y * 2
    sizes: list[tuple[int, int]] = []
    for text, scale, _ in rows:
        tw, th = _text_size(text, scale, 1)
        sizes.append((tw, th))
        max_text_w = max(max_text_w, tw)
        total_h += th + line_gap
    total_h -= line_gap

    panel_w = min(max_text_w + pad_x * 2, frame_w - 16)
    panel_h = min(total_h, frame_h - 16)
    x0, y0 = 10, 10
    x1, y1 = x0 + panel_w, y0 + panel_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (70, 75, 85), 1, cv2.LINE_AA)

    cursor_y = y0 + pad_y
    for (text, scale, color), (_tw, th) in zip(rows, sizes):
        baseline_y = cursor_y + th - 2
        cv2.putText(
            frame, text, (x0 + pad_x + 1, baseline_y + 1),
            cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, text, (x0 + pad_x, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA,
        )
        cursor_y += th + line_gap


def draw_skeleton_debug(
    frame,
    hand: HandPose,
    frame_w: int,
    frame_h: int,
    color=(0, 255, 180),
) -> None:
    pixels = []
    for i in range(len(hand.landmark)):
        x, y = landmark_to_pixel(hand, i, frame_w, frame_h)
        pixels.append((int(round(x)), int(round(y))))

    for a, b in SKELETON_EDGES:
        if a < len(pixels) and b < len(pixels):
            cv2.line(frame, pixels[a], pixels[b], color, 2, cv2.LINE_AA)
    for p in pixels:
        cv2.circle(frame, p, 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    for tip in (LM_INDEX_TIP, LM_THUMB_TIP):
        x, y = landmark_to_pixel(hand, tip, frame_w, frame_h)
        cv2.circle(frame, (int(x), int(y)), 7, color, -1, lineType=cv2.LINE_AA)


def main() -> None:
    camera_tracker = PalmCameraTracker(
        max_hands=2,
        min_detection_confidence=0.65,
        min_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        camera_tracker.close()
        raise RuntimeError("Cannot open camera. Check camera index / permissions.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    effect_index = 0
    pinch_cycler = DualPinchCycler(cooldown_frames=8)
    transition = TransitionFlash(duration_frames=12)
    corner_smoother = CornerSmoother(alpha=0.50)
    show_debug = False
    miss_frames = 0
    max_miss_frames = 8
    last_valid_corners: list[tuple[float, float]] | None = None

    window_title = "Day 02 — Hand Tracking Portal"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = camera_tracker.detect_rgb(rgb)
            left_hand, right_hand = map_hands_to_screen(detections, mirrored=True)

            status_text = "show both hands · tips form square"
            portal_corners = None
            portal_active = False
            left_pinching = False
            right_pinching = False

            if left_hand is not None and right_hand is not None:
                left_pinching = is_pinching(left_hand, frame_w, frame_h)
                right_pinching = is_pinching(right_hand, frame_w, frame_h)
                raw_corners = portal_corners_from_hands(
                    left_hand, right_hand, frame_w, frame_h
                )

                if is_valid_portal_quad(raw_corners, frame_w, frame_h):
                    portal_corners = corner_smoother.update(raw_corners)
                    last_valid_corners = portal_corners
                    miss_frames = 0
                    portal_active = True
                    if left_pinching and right_pinching:
                        status_text = "DUAL PINCH · release then pinch again to cycle"
                    elif left_pinching or right_pinching:
                        status_text = "pinch the OTHER hand too → change effect"
                    else:
                        status_text = "PORTAL ON · pinch BOTH hands to change effect"
                else:
                    miss_frames += 1
                    status_text = "move hands farther / form a larger square"
            else:
                miss_frames += 1
                left_pinching = False
                right_pinching = False
                if left_hand is None and right_hand is None:
                    status_text = "waiting for 2 hands…"
                else:
                    status_text = "need the other hand…"

            if (
                portal_corners is None
                and last_valid_corners is not None
                and miss_frames <= max_miss_frames
            ):
                portal_corners = last_valid_corners
                portal_active = False
                status_text = "tracking lost · holding last square…"

            if portal_corners is None or miss_frames > max_miss_frames:
                corner_smoother.reset()
                pinch_cycler.reset()
                if miss_frames > max_miss_frames:
                    last_valid_corners = None

            if left_hand is not None and right_hand is not None:
                if pinch_cycler.update(left_pinching, right_pinching):
                    effect_index = (effect_index + 1) % len(EFFECT_PIPELINE)
                    transition.start()
                    status_text = f"✦ effect → {EFFECT_LABELS[effect_index]}"

            if portal_corners is not None:
                frame = draw_portal(
                    frame,
                    portal_corners,
                    EFFECT_PIPELINE[effect_index],
                    is_active=portal_active,
                )

            if left_hand is not None:
                tip_color = (80, 255, 120) if left_pinching else (80, 200, 255)
                for tip in (LM_INDEX_TIP, LM_THUMB_TIP):
                    x, y = landmark_to_pixel(left_hand, tip, frame_w, frame_h)
                    cv2.circle(
                        frame,
                        (int(x), int(y)),
                        5 if left_pinching else 4,
                        tip_color,
                        -1,
                        cv2.LINE_AA,
                    )
            if right_hand is not None:
                tip_color = (80, 255, 120) if right_pinching else (255, 160, 80)
                for tip in (LM_INDEX_TIP, LM_THUMB_TIP):
                    x, y = landmark_to_pixel(right_hand, tip, frame_w, frame_h)
                    cv2.circle(
                        frame,
                        (int(x), int(y)),
                        5 if right_pinching else 4,
                        tip_color,
                        -1,
                        cv2.LINE_AA,
                    )

            if show_debug:
                if left_hand is not None:
                    draw_skeleton_debug(frame, left_hand, frame_w, frame_h, (0, 220, 255))
                if right_hand is not None:
                    draw_skeleton_debug(frame, right_hand, frame_w, frame_h, (255, 160, 80))

            frame = transition.apply(frame)
            draw_hud(frame, effect_index=effect_index, status_text=status_text)
            cv2.imshow(window_title, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("n"), 83):
                effect_index = (effect_index + 1) % len(EFFECT_PIPELINE)
                transition.start()
            if key in (ord("p"), 81):
                effect_index = (effect_index - 1) % len(EFFECT_PIPELINE)
                transition.start()
            if key == ord("d"):
                show_debug = not show_debug
    finally:
        camera_tracker.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("[day-02] Hand Tracking Portal — MediaPipe Tasks API")
    main()
