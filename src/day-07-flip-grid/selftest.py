"""
selftest.py — kiểm lõi Flip Grid, KHÔNG cần camera và không mở cửa sổ nào.

    python selftest.py

Cái đáng kiểm ở day này không phải MediaPipe (đã dùng nguyên từ day 02) mà là
máy trạng thái lật: đổi mặt có đúng lúc ô mỏng bằng 0 không, cooldown có chặn
được việc giữ tay một chỗ là lật liên tục không, sóng lật có đúng thứ tự không.
Mấy thứ đó chạy trên numpy thuần nên test được hết mà không cần webcam.
"""

from __future__ import annotations

import sys
import time
from typing import List

import numpy as np

import cv2

from flipgrid.grid import IDLE, FlipGrid
from flipgrid.hand_math import (
    MotionTracker,
    extended_finger_count,
    finger_extension_flags,
    is_open_palm,
)
from flipgrid.render import BG_COLOR, compose, tile_face

# Console Windows mặc định cp1252, không mã hoá nổi "✓" hay chữ có dấu.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

FAILS: List[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


class _LM:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float):
        self.x, self.y, self.z = x, y, 0.0


class _Hand:
    def __init__(self, landmarks):
        self.landmark = landmarks


# Bố cục bàn tay giả, toạ độ chuẩn hoá 0..1, lòng bàn tay hướng lên.
_MCP = {"index": (0.42, 0.66), "middle": (0.50, 0.64),
        "ring": (0.58, 0.66), "pinky": (0.65, 0.69)}
_ORDER = ("index", "middle", "ring", "pinky")


def fake_hand(open_fingers=("thumb",) + _ORDER) -> _Hand:
    """
    Dựng một bàn tay giả để thử bộ đếm ngón.

    Ngón duỗi thì đầu ngón vươn RA XA cổ tay; ngón gập thì đầu ngón quặp lại
    gần khớp, tức gần cổ tay hơn cả khớp giữa. Đó đúng là thứ
    finger_extension_flags đo.
    """
    pts = [None] * 21
    pts[0] = (0.50, 0.95)                       # cổ tay

    thumb_open = "thumb" in open_fingers
    pts[1] = (0.38, 0.86)
    pts[2] = (0.32, 0.81)
    if thumb_open:
        pts[3] = (0.24, 0.75)
        pts[4] = (0.15, 0.70)                   # vươn ra xa ngón út
    else:
        pts[3] = (0.40, 0.74)
        pts[4] = (0.52, 0.72)                   # quặp ngang qua lòng bàn tay

    base = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    for name in _ORDER:
        i = base[name]
        mx, my = _MCP[name]
        pts[i] = (mx, my)
        if name in open_fingers:
            pts[i + 1] = (mx, my - 0.11)        # pip
            pts[i + 2] = (mx, my - 0.19)        # dip
            pts[i + 3] = (mx, my - 0.27)        # tip — xa cổ tay nhất
        else:
            pts[i + 1] = (mx, my - 0.10)
            pts[i + 2] = (mx, my - 0.04)
            pts[i + 3] = (mx, my + 0.05)        # tip quặp lại, gần cổ tay
    return _Hand([_LM(x, y) for x, y in pts])


def fake_frame(w: int = 320, h: int = 180) -> np.ndarray:
    """Khung hình giả có gradient — để phân biệt được vùng nào bị đổi."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    frame[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    frame[:, :, 2] = 128
    return frame


# ==========================================================================


def test_reshape() -> None:
    print("\n1. Chia lưới")
    g = FlipGrid(1280, 720, cols=12, rows=7)
    check("đủ số ô", len(g) == 12 * 7, str(len(g)))
    check("ô đầu nằm ở gốc toạ độ", (g.tiles[0].x, g.tiles[0].y) == (0, 0))

    last = g.tiles[-1]
    check("ô cuối chạm sát mép phải", last.x + last.w == 1280,
          f"{last.x}+{last.w}")
    check("ô cuối chạm sát mép dưới", last.y + last.h == 720,
          f"{last.y}+{last.h}")

    # 1280 không chia hết cho 7 -> đây chính là chỗ dễ hở một vệt pixel
    g2 = FlipGrid(1280, 720, cols=7, rows=7)
    widths = [t.w for t in g2.tiles if t.row == 0]
    check("bề rộng chỉ lệch nhau tối đa 1 pixel", max(widths) - min(widths) <= 1,
          str(sorted(set(widths))))
    check("tổng bề rộng đúng bằng khung", sum(widths) == 1280, str(sum(widths)))

    check("mọi ô đều có kích thước dương", all(t.w > 0 and t.h > 0 for t in g2))

    g3 = FlipGrid(100, 100, cols=0, rows=-5)
    check("cols/rows sai vẫn kẹp về tối thiểu 1", len(g3) == 1, str(len(g3)))


def test_square_tiles() -> None:
    print("\n1b. Ô phải vuông")
    # Đặt thẳng cols/rows thì hình dạng ô phụ thuộc tỉ lệ khung hình. Chia theo
    # CỠ Ô mới ra vuông trên mọi khung — kiểm trên đủ mấy tỉ lệ hay gặp.
    #
    # Không thể vuông tuyệt đối: lưới phải phủ kín khung nên số hàng bắt buộc là
    # số nguyên, mà frame_h / bề_ngang_ô thì hiếm khi tròn. Tệ nhất là 480 với ô
    # 64px — 480/64 = 7.5, đứng đúng giữa hai lựa chọn, chọn kiểu gì cũng lệch.
    # Nên đặt ngưỡng theo TỈ LỆ chứ không theo pixel tuyệt đối.
    worst_ratio = 0.0
    for w, h in ((1280, 720), (640, 480), (1920, 1080), (800, 600), (1024, 768)):
        for tile_px in (64, 38, 24, 18):
            g = FlipGrid(w, h)
            g.reshape_square(w, h, tile_px)
            worst = max(abs(t.w - t.h) for t in g)
            ratio = worst / tile_px
            worst_ratio = max(worst_ratio, ratio)
            check(f"{w}x{h}, ô {tile_px}px: lệch vuông dưới 10% "
                  f"(lưới {g.cols}x{g.rows})",
                  ratio <= 0.10, f"lệch {worst}px = {ratio:.0%}")
    print(f"     lệch vuông tệ nhất trên 20 tổ hợp: {worst_ratio:.1%}")

    g = FlipGrid(1280, 720)
    g.reshape_square(1280, 720, 38)
    check("cỡ ô 38px cho lưới 34x19", (g.cols, g.rows) == (34, 19),
          f"{g.cols}x{g.rows}")
    check("nhớ lại cỡ ô đã đặt", g.tile_px == 38, str(g.tile_px))
    check("vẫn phủ kín khung", g.tiles[-1].x + g.tiles[-1].w == 1280
          and g.tiles[-1].y + g.tiles[-1].h == 720)

    g.reshape_square(1280, 720, 1)
    check("cỡ ô nhỏ vô lý vẫn bị kẹp lại", g.tile_px >= 6, str(g.tile_px))


def test_flip_cycle() -> None:
    print("\n2. Một vòng lật")
    g = FlipGrid(320, 180, cols=4, rows=2, flip_seconds=0.4, wave_seconds=0.0,
                 cooldown_seconds=0.0, hold_seconds=0.0)
    tile = g.tile_at(0, 0)
    check("lúc đầu nằm ở mặt 0", tile.face == 0)
    check("lúc đầu không co ngang", tile.scale_x == 1.0)

    g.touch([tile.center], radius=10.0)
    check("chạm vào thì bắt đầu lật", tile.flipping)

    g.update(0.1)   # tiến độ 0.25
    check("chưa qua nửa đường thì GIỮ NGUYÊN mặt cũ", tile.face == 0,
          f"progress={tile.progress:.2f}")
    check("đã co ngang lại", tile.scale_x < 0.75, f"{tile.scale_x:.3f}")

    g.update(0.1)   # tiến độ 0.5
    check("qua mốc giữa thì đổi sang mặt 1", tile.face == 1,
          f"progress={tile.progress:.2f}")
    check("đúng mốc giữa thì mỏng gần bằng 0", tile.scale_x < 0.02,
          f"{tile.scale_x:.4f}")

    g.update(0.2)   # tiến độ 1.0
    check("lật xong thì đứng yên", not tile.flipping, f"progress={tile.progress}")
    check("phẳng trở lại", abs(tile.scale_x - 1.0) < 1e-9, f"{tile.scale_x:.4f}")
    check("nằm lại ở mặt 1", tile.face == 1)

    # lật lần hai phải quay về mặt 0
    g.touch([tile.center], radius=10.0)
    g.update(0.4)
    check("lật tiếp lần hai thì về lại mặt 0", tile.face == 0)


def test_halfway_swap() -> None:
    print("\n3. Đổi mặt đúng lúc mỏng bằng 0")
    # Đây là bài quan trọng nhất của cả file: đổi mặt sớm hay muộn một nhịp là
    # thấy ô đổi nội dung trong lúc còn đang rộng — hỏng hẳn ảo giác lật.
    for step in (0.02, 0.05, 0.1, 0.13):
        g = FlipGrid(320, 180, cols=2, rows=1, flip_seconds=0.4, wave_seconds=0.0,
                     cooldown_seconds=0.0, hold_seconds=0.0)
        t = g.tile_at(0, 0)
        g.touch([t.center], radius=10.0)
        widest_after_swap = 0.0
        face_before = t.face
        swapped = False
        for _ in range(60):
            g.update(step)
            if not swapped and t.face != face_before:
                swapped = True
                widest_after_swap = t.scale_x
            if not t.flipping:
                break
        check(f"bước {step}s: đổi mặt khi ô còn rất mỏng",
              swapped and widest_after_swap < 0.55,
              f"scale lúc đổi = {widest_after_swap:.3f}")


def test_cooldown() -> None:
    print("\n4. Cooldown chặn lật liên hồi")
    g = FlipGrid(320, 180, cols=4, rows=2, flip_seconds=0.2, wave_seconds=0.0,
                 cooldown_seconds=0.5, hold_seconds=0.0)
    t = g.tile_at(0, 0)

    g.touch([t.center], radius=10.0)
    g.update(0.2)
    check("lật xong lần một", not t.flipping and t.face == 1)

    fired = g.touch([t.center], radius=10.0)
    check("giữ tay tại chỗ: chưa hết cooldown nên không lật lại", fired == 0,
          f"cooldown={t.cooldown:.2f}")

    g.update(0.6)
    fired = g.touch([t.center], radius=10.0)
    check("hết cooldown thì lật lại được", fired == 1)

    # Mô phỏng cả một chuỗi khung hình với bàn tay đứng yên: số lần lật phải
    # đếm được, không được bùng lên theo số khung.
    g2 = FlipGrid(320, 180, cols=4, rows=2, flip_seconds=0.2, wave_seconds=0.0,
                  cooldown_seconds=0.5, hold_seconds=0.0)
    t2 = g2.tile_at(1, 1)
    flips = 0
    for _ in range(120):          # 2 giây ở 60 fps
        flips += g2.touch([t2.center], radius=10.0)
        g2.update(1 / 60)
    check("tay đứng yên 2 giây chỉ lật vài lần chứ không phải mỗi khung một lần",
          2 <= flips <= 4, f"{flips} lần / 120 khung")


def test_touch_radius() -> None:
    print("\n5. Vùng quét")
    g = FlipGrid(320, 180, cols=8, rows=4, wave_seconds=0.0, cooldown_seconds=0.0,
                 hold_seconds=0.0)
    centre = (160.0, 90.0)

    fired = g.touch([centre], radius=1.0)
    check("bán kính quá nhỏ thì gần như không chạm ô nào", fired <= 1, str(fired))

    g.reset()
    fired = g.touch([centre], radius=40.0)
    check("bán kính vừa phải chỉ chạm ô quanh đó", 0 < fired < len(g), str(fired))

    g.reset()
    fired_all = g.touch([centre], radius=10_000.0)
    check("bán kính rất lớn thì chạm hết", fired_all == len(g), str(fired_all))

    g.reset()
    check("không có điểm nào thì không lật gì", g.touch([], radius=50.0) == 0)
    check("bán kính 0 thì không lật gì", g.touch([centre], radius=0.0) == 0)


def test_wave_order() -> None:
    print("\n6. Sóng lật lan theo khoảng cách")
    # hold_seconds=0: bài này kiểm THỨ TỰ lật, để mặc định thì ô lật xong lại
    # tự quay về giữa chừng và đếm không ra gì. Việc tự quay về có bài riêng.
    g = FlipGrid(320, 180, cols=8, rows=1, flip_seconds=0.2, wave_seconds=0.3,
                 cooldown_seconds=0.0, hold_seconds=0.0)
    near = g.tile_at(0, 0)
    far = g.tile_at(0, 7)
    g.touch([near.center], radius=10_000.0)

    check("ô gần khởi động ngay", near.delay == 0.0, f"{near.delay:.3f}")
    check("ô xa phải đợi", far.delay > near.delay, f"{far.delay:.3f}")

    # Ô đang đợi thì chưa được co ngang chút nào, nếu không sẽ thấy cả lưới
    # nhấp nháy cùng lúc thay vì gợn sóng.
    check("ô đang đợi vẫn phẳng nguyên", far.scale_x == 1.0)

    g.update(0.1)
    check("ô gần đã lật trước", near.face == 1 and far.face == 0,
          f"near={near.face} far={far.face}")

    for _ in range(30):
        g.update(0.05)
    check("cuối cùng mọi ô đều lật xong", g.flipped_count == len(g),
          f"{g.flipped_count}/{len(g)}")
    check("không còn ô nào đang động", g.busy_count == 0)


def test_local_only() -> None:
    print("\n7. Chỉ lật quanh bàn tay")
    # Đây là ràng buộc chính của cả tool: hiệu ứng phải BÁM theo bàn tay chứ
    # không loang ra cả màn hình. Kiểm bằng cách cho một bàn tay quét ngang
    # đúng một lần rồi đếm xem có bao nhiêu phần trăm lưới bị lật cùng lúc.
    W, H = 1280, 720
    g = FlipGrid(W, H, flip_seconds=0.34, wave_seconds=0.10,
                 cooldown_seconds=0.35, hold_seconds=0.5)
    g.reshape_square(W, H, 38)
    span = 130.0                      # bề ngang bàn tay thường thấy
    radius = span * 0.85              # BRUSH_SPAN_FACTOR của main.py

    peak = 0
    for i in range(90):               # 3 giây ở 30 fps
        t = i / 89.0
        x = 120 + t * (W - 240)
        g.touch([(x, H * 0.5)], radius=radius)
        g.update(1 / 30)
        peak = max(peak, g.flipped_count + g.busy_count)

    ratio = peak / len(g)
    check("lúc đông nhất cũng chưa tới 30% lưới bị đụng", ratio < 0.30,
          f"{peak}/{len(g)} = {ratio:.0%}")

    for _ in range(60):
        g.update(1 / 30)
    check("bỏ tay ra thì lưới tự sạch trơn",
          g.flipped_count == 0 and g.busy_count == 0,
          f"lật={g.flipped_count} động={g.busy_count}")

    # Giữ lâu hơn thì vệt dài ra — chính là cái nút chỉnh độ rộng vùng lật.
    g2 = FlipGrid(W, H, flip_seconds=0.34, wave_seconds=0.10,
                  cooldown_seconds=0.35, hold_seconds=3.0)
    g2.reshape_square(W, H, 38)
    peak2 = 0
    for i in range(90):
        t = i / 89.0
        g2.touch([(120 + t * (W - 240), H * 0.5)], radius=radius)
        g2.update(1 / 30)
        peak2 = max(peak2, g2.flipped_count + g2.busy_count)
    check("giữ lâu hơn thì vùng lật rộng hơn hẳn", peak2 > peak * 1.3,
          f"{peak2} vs {peak}")
    print(f"     đỉnh: giữ 0.5s -> {peak} ô ({peak/len(g):.0%}), "
          f"giữ 3.0s -> {peak2} ô ({peak2/len(g2):.0%})")


def test_reset() -> None:
    print("\n7b. Reset")
    g = FlipGrid(320, 180, cols=6, rows=4, flip_seconds=0.1, wave_seconds=0.05,
                 hold_seconds=0.0)
    for tile in g.tiles:
        g.touch([tile.center], radius=4.0)
    for _ in range(6):
        g.update(0.05)
    check("có ô đang ở mặt sau trước khi reset", g.flipped_count > 0,
          str(g.flipped_count))

    g.reset()
    check("reset đưa hết về mặt 0", g.flipped_count == 0)
    check("reset dừng mọi hoạt hình", g.busy_count == 0)
    check("reset xoá cooldown", all(t.cooldown == 0.0 for t in g))
    check("reset xoá cả hẹn giờ quay về", all(t.hold == 0.0 for t in g))


def test_update_guards() -> None:
    print("\n8. Bước thời gian bất thường")
    g = FlipGrid(320, 180, cols=4, rows=2, flip_seconds=0.3, wave_seconds=0.0,
                 cooldown_seconds=0.0, hold_seconds=0.0)
    t = g.tile_at(0, 0)
    g.touch([t.center], radius=10.0)

    g.update(0.0)
    check("dt = 0 thì không nhúc nhích", t.progress == 0.0)
    g.update(-5.0)
    check("dt âm cũng không làm gì", t.progress == 0.0)

    g.update(999.0)
    check("dt khổng lồ vẫn kẹp tiến độ ở 1.0", t.progress == IDLE, str(t.progress))
    check("và vẫn kịp đổi mặt đúng một lần", t.face == 1, str(t.face))

    g2 = FlipGrid(320, 180, cols=4, rows=2, flip_seconds=0.3, wave_seconds=0.0,
                  cooldown_seconds=0.0, hold_seconds=0.0)
    t2 = g2.tile_at(0, 1)
    g2.touch([t2.center], radius=10.0)
    for _ in range(1000):
        g2.update(0.001)
    check("nhiều bước tí hon cũng chỉ đổi mặt một lần", t2.face == 1)


def test_fingers() -> None:
    print("\n9. Đếm ngón duỗi")
    W, H = 1280, 720

    flags = finger_extension_flags(fake_hand(), W, H)
    check("bàn tay xoè: cả 5 ngón đều duỗi", all(flags.values()), str(flags))
    check("bàn tay xoè qua được cổng 5 ngón", is_open_palm(fake_hand(), W, H))

    fist = fake_hand(open_fingers=())
    check("nắm đấm: không ngón nào duỗi", extended_finger_count(fist, W, H) == 0,
          str(finger_extension_flags(fist, W, H)))
    check("nắm đấm KHÔNG qua được cổng", not is_open_palm(fist, W, H))

    peace = fake_hand(open_fingers=("index", "middle"))
    check("giơ hai ngón đếm đúng 2", extended_finger_count(peace, W, H) == 2,
          str(finger_extension_flags(peace, W, H)))
    check("hai ngón chưa đủ để quét", not is_open_palm(peace, W, H))

    four = fake_hand(open_fingers=_ORDER)          # bốn ngón, gập ngón cái
    check("thiếu mỗi ngón cái vẫn bị chặn", not is_open_palm(four, W, H),
          str(finger_extension_flags(four, W, H)))
    check("nhưng hạ ngưỡng xuống 4 thì qua", is_open_palm(four, W, H, need=4))


def test_motion() -> None:
    print("\n10. Đo tốc độ bàn tay")
    m = MotionTracker(smoothing=0.0)   # tắt làm mượt cho dễ kiểm số

    check("khung đầu tiên chưa có tốc độ", m.update("Right", (100.0, 100.0), 0.0) == 0.0)
    v = m.update("Right", (200.0, 100.0), 0.5)
    check("đi 100px trong 0.5s = 200px/s", abs(v - 200.0) < 1e-6, f"{v:.2f}")

    check("tay đứng yên thì tốc độ về 0",
          m.update("Right", (200.0, 100.0), 1.0) == 0.0)

    # Hai tay không được lẫn số của nhau.
    m2 = MotionTracker(smoothing=0.0)
    m2.update("Left", (0.0, 0.0), 0.0)
    m2.update("Right", (500.0, 500.0), 0.0)
    m2.update("Left", (10.0, 0.0), 0.1)
    m2.update("Right", (500.0, 500.0), 0.1)
    check("mỗi tay có tốc độ riêng",
          abs(m2.speed_of("Left") - 100.0) < 1e-6 and m2.speed_of("Right") == 0.0,
          f"L={m2.speed_of('Left'):.1f} R={m2.speed_of('Right'):.1f}")

    # Mất dấu tay rồi thấy lại ở chỗ khác: cú nhảy đó không phải chuyển động.
    m3 = MotionTracker(smoothing=0.0, forget_seconds=0.5)
    m3.update("Right", (0.0, 0.0), 0.0)
    jump = m3.update("Right", (900.0, 0.0), 3.0)
    check("mất dấu lâu rồi thấy lại thì không tính thành tốc độ", jump == 0.0,
          f"{jump:.1f}")

    # Làm mượt: một khung nhiễu không được đẩy vọt tốc độ lên.
    m4 = MotionTracker(smoothing=0.8)
    m4.update("Right", (0.0, 0.0), 0.0)
    for i in range(1, 6):
        m4.update("Right", (0.0, 0.0), i * 0.033)
    spike = m4.update("Right", (60.0, 0.0), 6 * 0.033)
    check("một khung rung không làm tốc độ vọt lên", spike < 400.0, f"{spike:.1f}")

    m4.reset()
    check("reset xoá sạch", m4.speed_of("Right") == 0.0)


def test_auto_return() -> None:
    print("\n11. Lật xong tự quay về chỗ cũ")
    g = FlipGrid(320, 180, cols=4, rows=2, flip_seconds=0.2, wave_seconds=0.0,
                 cooldown_seconds=0.0, hold_seconds=0.5)
    t = g.tile_at(0, 0)
    g.touch([t.center], radius=10.0)

    for _ in range(4):
        g.update(0.05)
    check("lật xong nằm ở mặt sau", t.face == 1 and not t.flipping)
    check("và đã hẹn giờ quay về", t.hold > 0.0, f"{t.hold:.2f}")

    g.update(0.3)
    check("chưa hết giờ giữ thì vẫn ở mặt sau", t.face == 1, f"hold={t.hold:.2f}")

    g.update(0.25)
    check("hết giờ giữ thì tự lật về", t.flipping, f"progress={t.progress:.2f}")
    for _ in range(6):
        g.update(0.05)
    check("về đúng mặt gốc", t.face == 0 and not t.flipping)
    check("không tự hẹn giờ lật tiếp lần nữa", t.hold == 0.0)

    # Lật một loạt ô rồi để yên: phải tự dọn sạch, không sót ô nào.
    g2 = FlipGrid(320, 180, cols=6, rows=4, flip_seconds=0.15, wave_seconds=0.05,
                  cooldown_seconds=0.0, hold_seconds=0.4)
    g2.touch([(160.0, 90.0)], radius=10_000.0)
    for _ in range(60):
        g2.update(0.05)
    check("để yên thì cả lưới tự về mặt gốc",
          g2.flipped_count == 0 and g2.busy_count == 0,
          f"lật={g2.flipped_count} động={g2.busy_count}")

    # hold_seconds = 0: ô nằm lì ở mặt sau, không tự về.
    g3 = FlipGrid(320, 180, cols=4, rows=2, flip_seconds=0.2, wave_seconds=0.0,
                  cooldown_seconds=0.0, hold_seconds=0.0)
    t3 = g3.tile_at(0, 0)
    g3.touch([t3.center], radius=10.0)
    for _ in range(40):
        g3.update(0.05)
    check("đặt hold_seconds=0 thì ô nằm lì ở mặt sau", t3.face == 1 and not t3.flipping)


def test_face_is_in_place() -> None:
    print("\n12. Mặt sau lấy đúng từ chỗ của ô")
    # Ràng buộc: lật KHÔNG được đổi cảnh vật. Ô nào lật thì vẫn là cảnh của ô
    # đó, chỉ soi ngược lại. Bản trước dựng mặt sau từ CẢ khung hình nên ô mép
    # trái lật xong lại hiện nội dung mép phải — cảnh nhảy chỗ.
    frame = fake_frame(320, 180)
    g = FlipGrid(320, 180, cols=4, rows=2, hold_seconds=0.0)
    t = g.tile_at(0, 0)

    front = tile_face(frame, t)
    check("mặt trước đúng bằng vùng ảnh của ô",
          np.array_equal(front, frame[t.y:t.y + t.h, t.x:t.x + t.w]))

    t.face = 1
    back = tile_face(frame, t)
    own = frame[t.y:t.y + t.h, t.x:t.x + t.w]
    check("mặt sau là chính ô đó soi ngược",
          np.array_equal(back, cv2.flip(own, 1)))
    check("mặt sau vẫn khác mặt trước", not np.array_equal(back, own))

    # Điểm mấu chốt: mặt sau chỉ được lấy từ pixel BÊN TRONG ô, không đi vay
    # chỗ khác trên khung hình.
    same_pixels = np.array_equal(np.sort(back.reshape(-1, 3), axis=0),
                                 np.sort(own.reshape(-1, 3), axis=0))
    check("mặt sau dùng đúng tập pixel của ô, không vay chỗ khác", same_pixels)

    far = g.tile_at(1, 3)
    far.face = 1
    far_back = tile_face(frame, far)
    check("ô ở góc kia cũng chỉ soi phần của nó",
          np.array_equal(far_back,
                         cv2.flip(frame[far.y:far.y + far.h,
                                        far.x:far.x + far.w], 1)))


def test_compose() -> None:
    print("\n13. Ghép hình")
    frame = fake_frame()
    g = FlipGrid(frame.shape[1], frame.shape[0], cols=4, rows=2,
                 flip_seconds=0.2, wave_seconds=0.0, cooldown_seconds=0.0,
                 hold_seconds=0.0)

    out = compose(frame, g)
    check("chưa ai chạm thì ảnh ra y hệt ảnh vào", np.array_equal(out, frame))
    check("không sửa vào ảnh gốc", np.array_equal(frame, fake_frame()))

    t = g.tile_at(0, 0)
    g.touch([t.center], radius=5.0)
    g.update(0.1)
    out = compose(frame, g)
    check("ô đang lật thì khác ảnh gốc",
          not np.array_equal(out[t.y:t.y + t.h, t.x:t.x + t.w],
                             frame[t.y:t.y + t.h, t.x:t.x + t.w]))
    other = g.tile_at(1, 3)
    check("ô chưa đụng tới vẫn nguyên vẹn",
          np.array_equal(out[other.y + 2:other.y + other.h - 2,
                             other.x + 2:other.x + other.w - 2],
                         frame[other.y + 2:other.y + other.h - 2,
                               other.x + 2:other.x + other.w - 2]))

    # đúng mốc mỏng nhất: hai mép ô phải là nền tối
    g2 = FlipGrid(frame.shape[1], frame.shape[0], cols=4, rows=2,
                  flip_seconds=0.2, wave_seconds=0.0, cooldown_seconds=0.0,
                  hold_seconds=0.0)
    t2 = g2.tile_at(0, 0)
    g2.touch([t2.center], radius=5.0)
    g2.update(0.1)
    out2 = compose(frame, g2)
    corner = tuple(int(v) for v in out2[t2.y + t2.h // 2, t2.x + 1])
    check("mép ô lộ ra nền tối khi ô co lại", corner == BG_COLOR, str(corner))

    g2.update(0.2)
    out3 = compose(frame, g2)
    got = out3[t2.y:t2.y + t2.h, t2.x:t2.x + t2.w]
    want = cv2.flip(frame[t2.y:t2.y + t2.h, t2.x:t2.x + t2.w], 1)
    check("lật xong ô hiện đúng chính nó soi ngược", np.array_equal(got, want))

    # Chạy bình thường KHÔNG được kẻ viền ô: viền lộ ra ngay là hiệu ứng phần
    # mềm. Ô đã lật xong phải khớp từng pixel với ảnh soi ngược, kể cả sát mép.
    plain = compose(frame, g2)
    check("không kẻ viền quanh ô đã lật",
          np.array_equal(plain[t2.y:t2.y + t2.h, t2.x], want[:, 0]))
    seamed = compose(frame, g2, show_all_seams=True)
    check("nhưng bật phím g thì hiện lưới để soi",
          not np.array_equal(seamed, plain))


def test_perf() -> None:
    print("\n14. Chi phí ghép hình")
    frame = fake_frame(1280, 720)
    g = FlipGrid(1280, 720, flip_seconds=0.3, wave_seconds=0.1,
                 hold_seconds=0.0)
    g.reshape_square(1280, 720, 38)

    compose(frame, g)
    t0 = time.perf_counter()
    for _ in range(10):
        compose(frame, g)
    idle_ms = (time.perf_counter() - t0) / 10 * 1000

    # Trường hợp xấu nhất: bán kính vô hạn để mọi ô cùng lật một lúc. Chạy
    # thật thì không bao giờ tới mức này (mục 7 đo được đỉnh dưới 30% lưới),
    # nhưng đo trần cho chắc.
    g.touch([(640.0, 360.0)], radius=10_000.0)
    g.update(0.05)
    t0 = time.perf_counter()
    for _ in range(10):
        compose(frame, g)
    busy_ms = (time.perf_counter() - t0) / 10 * 1000

    print(f"     lưới đứng yên {idle_ms:.2f} ms · cả lưới đang lật {busy_ms:.2f} ms")
    check("lưới đứng yên gần như không tốn gì", idle_ms < 6.0, f"{idle_ms:.2f}ms")
    check("kể cả lúc cả lưới lật vẫn kịp 30fps", busy_ms < 25.0, f"{busy_ms:.2f}ms")


def main() -> int:
    print("=" * 62)
    print("Flip Grid — self-test")
    print("=" * 62)
    for fn in (
        test_reshape,
        test_square_tiles,
        test_flip_cycle,
        test_halfway_swap,
        test_cooldown,
        test_touch_radius,
        test_wave_order,
        test_local_only,
        test_reset,
        test_update_guards,
        test_fingers,
        test_motion,
        test_auto_return,
        test_face_is_in_place,
        test_compose,
        test_perf,
    ):
        fn()

    print("\n" + "=" * 62)
    if FAILS:
        print(f"THẤT BẠI: {len(FAILS)}")
        for name in FAILS:
            print("  - " + name)
        return 1
    print("TẤT CẢ ĐỀU PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
