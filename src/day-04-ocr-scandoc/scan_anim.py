"""
scan_anim.py - Hiệu ứng quét tài liệu.

Nguyên lý: dựng sẵn 2 phiên bản ảnh (mờ-xám và sáng-rõ). Mỗi khung hình chỉ
dán phần "đã quét" của ảnh sáng đè lên ảnh mờ, rồi ghép thêm vệt sáng.
Nhờ vậy chạy mượt 60fps mà không phải xử lý lại toàn bộ ảnh.

Các lớp tĩnh (vệt sáng, khung ngắm, lưới ngắm, thanh tiến độ) đều được dựng
một lần trong __init__ nên vòng lặp animation chỉ còn vài thao tác paste.
"""

from __future__ import annotations

import bisect
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

RGB = Tuple[int, int, int]

ACCENT: RGB = (61, 189, 181)       # teal — trùng --accent (dark) của index.html
ACCENT_WARM: RGB = (232, 149, 92)  # --warm, dùng cho công thức


class ScanRenderer:
    """Dựng từng khung hình của hiệu ứng quét cho một ảnh."""

    GLOW_H = 190        # chiều cao dải sáng (gồm cả hào quang phía trước)
    GLOW_ANCHOR = 150   # vị trí lõi vệt sáng bên trong dải
    GRID = 68           # bước lưới ngắm trên vùng chưa quét
    RAIL_W = 4          # bề rộng thanh tiến độ mép phải

    def __init__(
        self,
        pil_img: Image.Image,
        accent: RGB = ACCENT,
        warm: RGB = ACCENT_WARM,
    ):
        self.accent = accent
        self.warm = warm
        self.bright = pil_img.convert("RGBA")
        self.w, self.h = self.bright.size

        self.dim = self._make_dim()
        self.glow = self._make_glow()
        self.frame_deco = self._make_frame()
        self.rail_track = self._make_rail()

        self._boxes: List = []
        self._box_tops: List[float] = []
        self._overlay_cache: dict = {}

    # ---------------- thành phần tĩnh ----------------

    def _make_dim(self) -> Image.Image:
        """Nền chưa quét: xám lạnh, tối, có vân ngang + lưới ngắm mờ."""
        arr = np.asarray(self.bright.convert("L").convert("RGBA"), dtype=np.float32)
        arr[..., :3] = arr[..., :3] * 0.32 + 24.0
        arr[..., 2] += 14.0                 # ngả lạnh
        arr[::3, :, :3] *= 0.88             # vân ngang kiểu máy scan
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

        grid = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(grid)
        col = (*self.accent, 20)
        for x in range(self.GRID, self.w, self.GRID):
            d.line([(x, 0), (x, self.h)], fill=col, width=1)
        for y in range(self.GRID, self.h, self.GRID):
            d.line([(0, y), (self.w, y)], fill=col, width=1)
        img.alpha_composite(grid)
        return img

    def _make_glow(self) -> Image.Image:
        """
        Vệt quét 3 lớp: hào quang rộng phía sau, lõi trắng chói, và một vạch
        "echo" mảnh chạy trước — đọc ra ngay là đầu quét đang đi xuống.
        """
        h, w = self.GLOW_H, self.w
        y = np.arange(h, dtype=np.float32) - self.GLOW_ANCHOR
        tail = y < 0   # phần đã quét
        head = y >= 0  # phần chưa quét

        halo = np.zeros(h, dtype=np.float32)
        halo[tail] = 96.0 * np.exp(y[tail] / 46.0)
        halo[head] = 120.0 * np.exp(-y[head] / 7.0)

        echo = 74.0 * np.exp(-((y + 9.0) ** 2) / 5.0)   # vạch mảnh phía sau lõi
        edge = 130.0 * np.exp(-((y - 3.5) ** 2) / 3.0)  # gờ sáng ngay trước lõi
        alpha = np.clip(halo + echo + edge, 0, 255)

        core = np.abs(y) <= 1.4
        alpha[core] = 255.0

        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = self.accent
        # lõi ngả trắng cho cảm giác chói, hào quang giữ nguyên màu accent
        white = np.clip(np.abs(y) / 3.0, 0.0, 1.0)[:, None]
        for ch in range(3):
            arr[..., ch] = (255 * (1 - white) + self.accent[ch] * white).astype(np.uint8)
        arr[..., 3] = alpha.astype(np.uint8)[:, None]

        # mảnh dần ở hai mép trái/phải cho đỡ cứng
        fade = np.ones(w, dtype=np.float32)
        m = max(1, int(w * 0.06))
        fade[:m] = np.linspace(0.2, 1.0, m)
        fade[-m:] = np.linspace(1.0, 0.2, m)
        arr[..., 3] = (arr[..., 3] * fade[None, :]).astype(np.uint8)
        return Image.fromarray(arr, "RGBA")

    def _make_frame(self) -> Image.Image:
        """Khung ngắm 4 góc + viền mảnh, kiểu máy quét chuyên dụng."""
        layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        col = (*self.accent, 200)
        L = int(min(self.w, self.h) * 0.07) + 12
        p = 7
        for (x, y, dx, dy) in (
            (p, p, 1, 1),
            (self.w - p, p, -1, 1),
            (p, self.h - p, 1, -1),
            (self.w - p, self.h - p, -1, -1),
        ):
            d.line([(x, y), (x + dx * L, y)], fill=col, width=3)
            d.line([(x, y), (x, y + dy * L)], fill=col, width=3)
            # vạch phụ ngắn, lệch vào trong — chi tiết nhỏ nhưng "ra chất" máy quét
            d.line([(x + dx * 13, y + dy * 13), (x + dx * 13, y + dy * 30)],
                   fill=(*self.accent, 110), width=1)
        d.rectangle([1, 1, self.w - 2, self.h - 2], outline=(*self.accent, 55), width=1)
        return layer

    def _make_rail(self) -> Image.Image:
        """Rãnh tiến độ mép phải (phần nền, luôn hiện)."""
        layer = Image.new("RGBA", (self.RAIL_W, self.h), (*self.accent, 34))
        return layer

    # ---------------- kết quả ----------------

    def set_boxes(self, boxes: Sequence, scale: float = 1.0) -> None:
        """boxes: danh sách ocr_core.Box (toạ độ ảnh gốc), scale: gốc -> hiển thị."""
        items = []
        for b in boxes:
            poly = [(float(x) * scale, float(y) * scale) for x, y in b.poly]
            top = min(p[1] for p in poly)
            items.append((top, poly, b.kind))
        items.sort(key=lambda z: z[0])
        self._boxes = items
        self._box_tops = [z[0] for z in items]
        self._overlay_cache.clear()

    def _overlay(self, count: int) -> Optional[Image.Image]:
        if count <= 0:
            return None
        if count in self._overlay_cache:
            return self._overlay_cache[count]
        layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for i, (_, poly, kind) in enumerate(self._boxes[:count]):
            col = self.warm if kind == "formula" else self.accent
            fresh = i >= count - 2  # 2 hộp vừa lộ ra được nhấn sáng hơn
            d.polygon(
                poly,
                fill=(*col, 86 if fresh else 30),
                outline=(*col, 255 if fresh else 205),
            )
        self._overlay_cache.clear()  # chỉ giữ 1 khung, tiết kiệm RAM
        self._overlay_cache[count] = layer
        return layer

    # ---------------- khung hình ----------------

    def frame(self, y: float, reveal_boxes: bool = True) -> Image.Image:
        """y: vị trí vệt quét (px, hệ toạ độ ảnh hiển thị)."""
        y = max(0.0, min(float(self.h), y))
        yi = int(round(y))

        im = self.dim.copy()
        if yi > 0:
            im.paste(self.bright.crop((0, 0, self.w, yi)), (0, 0))

        if reveal_boxes and self._boxes:
            n = bisect.bisect_right(self._box_tops, y)
            ov = self._overlay(n)
            if ov is not None:
                im.alpha_composite(ov)

        gy = yi - self.GLOW_ANCHOR
        src_top = max(0, -gy)
        src_bot = min(self.GLOW_H, self.h - gy)
        if src_bot > src_top:
            im.alpha_composite(self.glow.crop((0, src_top, self.w, src_bot)), (0, max(0, gy)))

        # thanh tiến độ mép phải
        rx = self.w - self.RAIL_W - 1
        im.alpha_composite(self.rail_track, (rx, 0))
        if yi > 0:
            im.alpha_composite(
                Image.new("RGBA", (self.RAIL_W, yi), (*self.accent, 225)), (rx, 0)
            )

        im.alpha_composite(self.frame_deco)
        return im

    def final(self) -> Image.Image:
        """Khung cuối: ảnh sáng đầy đủ + toàn bộ hộp kết quả."""
        im = self.bright.copy()
        if self._boxes:
            layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)
            for _, poly, kind in self._boxes:
                col = self.warm if kind == "formula" else self.accent
                d.polygon(poly, fill=(*col, 30), outline=(*col, 210))
            im.alpha_composite(layer)
        im.alpha_composite(self.frame_deco)
        return im

    def idle(self) -> Image.Image:
        im = self.bright.copy()
        im.alpha_composite(self.frame_deco)
        return im


class ScanAnimator:
    """Điều khiển vòng lặp animation trên một tkinter Canvas."""

    FPS_MS = 16
    SPEED = 620.0  # px/giây

    def __init__(self, widget, on_frame, on_done=None):
        self.widget = widget  # bất kỳ widget tk nào, dùng .after()
        self.on_frame = on_frame  # callable(PIL.Image)
        self.on_done = on_done
        self.renderer: Optional[ScanRenderer] = None
        self._y = 0.0
        self._job = None
        self._running = False
        self._finishing = False
        self._last_ms = 0.0

    def start(self, renderer: ScanRenderer) -> None:
        self.stop()
        self.renderer = renderer
        self._y = 0.0
        self._running = True
        self._finishing = False
        self._last_ms = 0.0
        self._tick()

    def finish(self) -> None:
        """OCR xong: cho vệt quét chạy nốt lượt hiện tại rồi dừng."""
        self._finishing = True

    def stop(self) -> None:
        self._running = False
        if self._job is not None:
            try:
                self.widget.after_cancel(self._job)
            except Exception:
                pass
            self._job = None

    @property
    def running(self) -> bool:
        return self._running

    def _tick(self) -> None:
        if not self._running or self.renderer is None:
            return
        now = time.monotonic()
        dt = 0.016 if not self._last_ms else min(0.05, now - self._last_ms)
        self._last_ms = now

        self._y += self.SPEED * dt
        h = self.renderer.h

        if self._y >= h + self.renderer.GLOW_H * 0.3:
            if self._finishing:
                self._running = False
                self.on_frame(self.renderer.final())
                if self.on_done:
                    self.on_done()
                return
            self._y = -self.renderer.GLOW_H * 0.2  # lặp lại lượt quét

        self.on_frame(self.renderer.frame(self._y))
        self._job = self.widget.after(self.FPS_MS, self._tick)


def fit_image(img_bgr: np.ndarray, max_w: int, max_h: int) -> Tuple[Image.Image, float]:
    """BGR ndarray -> PIL RGB vừa khung, trả kèm hệ số thu nhỏ."""
    h, w = img_bgr.shape[:2]
    s = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    pil = Image.fromarray(img_bgr[:, :, ::-1])
    if s < 1.0:
        pil = pil.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    return pil, s
