"""
bpe_viz.py — phần nhìn thấy được của BPE.

Ba khung hình:

  TokenStrip     dải token, có hoạt hình HAI Ô TRƯỢT VÀO NHAU thành một —
                 đây chính là "cách nó chạy" mà văn bản không diễn tả nổi
  MergeCurve     corpus co lại thế nào qua từng lần gộp
  CostBars       cùng một câu, hai bộ mã hoá, chênh nhau bao nhiêu token

Không phụ thuộc Tk, chỉ trả về PIL.Image.
"""

from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (10, 14, 22)
PANEL = (17, 24, 36)
LINE = (44, 54, 68)
TEXT = (127, 147, 173)
TEXT_HI = (232, 241, 255)

TEAL = (94, 234, 212)
BLUE = (96, 165, 250)
VIOLET = (167, 139, 250)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)

# Màu luân phiên cho các token cạnh nhau — mắt cần thấy RANH GIỚI, không cần
# biết token nào là gì. Sáu màu đủ để hai ô liền kề không bao giờ trùng.
PALETTE = [
    (56, 128, 160), (66, 106, 156), (98, 92, 150),
    (52, 132, 128), (104, 100, 132), (60, 116, 168),
]


# Font cho phần vẽ bằng Pillow.
#
# KHÔNG dùng ImageFont.load_default() ở đây. Font mặc định của Pillow không có
# glyph tiếng Việt: đã đo, "ế" "ộ" "ữ" cho ra ĐÚNG cùng một lượng mực và cùng
# bề rộng với ô tofu (61 px ink, 8.0 px rộng) — tức là cả ba đều là ô vuông
# rỗng. Với một tool chuyên cắt token tiếng Việt thì cả dải token sẽ thành một
# hàng ô vuông, không đọc được gì.
#
# Nên dò font hệ thống thật, ưu tiên font chữ đơn cách (mono) để các ô token
# rộng đều nhau.
_FONT_PREFS = (
    "CascadiaCode.ttf", "CascadiaMono.ttf",     # Windows 11 có sẵn
    "consola.ttf",                              # Windows, lùi về
    "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf",   # Linux
    "Menlo.ttc", "SFNSMono.ttf",                # macOS
    "segoeui.ttf", "arial.ttf",                 # cùng lắm thì font thường
)
_FONT_DIRS = (
    r"C:\Windows\Fonts",
    "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
    "/System/Library/Fonts", "/Library/Fonts",
)
_font_path_cached: Optional[str] = None
_font_probed = False


def _find_font() -> Optional[str]:
    global _font_path_cached, _font_probed
    if _font_probed:
        return _font_path_cached
    _font_probed = True
    for name in _FONT_PREFS:
        for d in _FONT_DIRS:
            p = os.path.join(d, name)
            if os.path.exists(p):
                _font_path_cached = p
                return p
    return None


def _font(size: int, mono: bool = True) -> ImageFont.ImageFont:
    path = _find_font()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _mix(a, b, t: float):
    t = max(0.0, min(1.0, t))
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


class _TextCache:
    """Nhãn dựng sẵn thành tile RGBA. Vẽ chữ là phần đắt nhất của mỗi khung."""

    def __init__(self, font, limit: int = 500):
        self.font = font
        self.limit = limit
        self._d: Dict[tuple, Image.Image] = {}
        # Chiều cao tile phải chừa chỗ cho dấu CHỒNG của tiếng Việt: "ế" là dấu
        # mũ cộng dấu sắc xếp lên nhau, cao hơn hẳn chữ hoa. Đóng cứng 15px như
        # trước là cụt mất phần dấu. Đo thẳng từ font rồi cộng biên an toàn.
        try:
            top, bottom = font.getbbox("ỄẦgjy")[1], font.getbbox("ỄẦgjy")[3]
            self.h = max(12, bottom - min(0, top) + 2)
        except Exception:
            self.h = 18

    def tile(self, text: str, col) -> Image.Image:
        key = (text, col)
        t = self._d.get(key)
        if t is None:
            w = max(1, int(self.font.getlength(text)) + 2)
            t = Image.new("RGBA", (w, self.h), (0, 0, 0, 0))
            ImageDraw.Draw(t).text((0, 0), text, font=self.font, fill=(*col, 255))
            if len(self._d) > self.limit:
                self._d.clear()
            self._d[key] = t
        return t

    def width(self, text: str) -> int:
        return int(self.font.getlength(text))

    def clear(self) -> None:
        self._d.clear()


# ==========================================================================
# Dải token — có hoạt hình gộp
# ==========================================================================


class TokenStrip:
    """
    Vẽ một dãy token thành các ô liền nhau, và diễn hoạt cảnh gộp.

    Vòng đời một bước gộp (biến `phase` chạy 0→1):

        0.00–0.35  hai ô sắp gộp nhấp nháy viền vàng
        0.35–0.75  chúng trượt sát vào nhau, khe hở đóng lại
        0.75–1.00  hoá thành MỘT ô, các ô phía sau dồn lên lấp chỗ trống

    Nhìn 3 bước là hiểu BPE, đọc 3 đoạn văn thì chưa chắc.
    """

    PAD_X = 10
    BOX_H = 46
    GAP = 8
    ROW_GAP = 14

    def __init__(self, width: int = 640, height: int = 300):
        self.f = _font(15)
        self.f_small = _font(11)
        self.cache = _TextCache(self.f)
        self.cache_small = _TextCache(self.f_small)
        self.resize(width, height)

        self.pieces: List[str] = []
        self.merge_at: int = -1      # vị trí ô trái của cặp sắp gộp
        self.merge_result: str = ""
        self.phase: float = 0.0
        self.caption: str = ""
        self.rank: Optional[int] = None
        self.highlight: Optional[int] = None

    def resize(self, width: int, height: int) -> None:
        self.w = max(320, int(width))
        self.h = max(120, int(height))

    def set_tokens(self, pieces: Sequence[str], caption: str = "") -> None:
        self.pieces = list(pieces)
        self.merge_at = -1
        self.phase = 0.0
        self.caption = caption
        self.rank = None

    def set_merge(self, pieces: Sequence[str], at: int, result: str,
                  phase: float, rank: Optional[int] = None,
                  caption: str = "") -> None:
        self.pieces = list(pieces)
        self.merge_at = at
        self.merge_result = result
        self.phase = max(0.0, min(1.0, phase))
        self.rank = rank
        self.caption = caption

    # ------------------------------------------------------------------

    def _wid(self, txt: str) -> float:
        return self.cache.width(txt) + 18

    def _boxes(self) -> List[dict]:
        """
        Dựng danh sách ô để vẽ, đã tính cả hiệu ứng gộp.

        Mấu chốt để hiệu ứng ĐỌC ĐƯỢC: bề rộng của cặp đang gộp co liên tục từ
        (w_trái + w_phải + khe) xuống w_gộp. Nhờ vậy mọi ô phía sau trượt sang
        trái một cách mượt, thay vì nhảy cóc khi hai ô biến thành một.
        """
        ph, a = self.phase, self.merge_at
        merging = a >= 0 and a + 1 < len(self.pieces)
        out: List[dict] = []

        i = 0
        while i < len(self.pieces):
            if merging and i == a:
                w1, w2 = self._wid(self.pieces[a]), self._wid(self.pieces[a + 1])
                wm = self._wid(self.merge_result)
                if ph < 0.35:
                    out.append(dict(kind="pair", w=w1 + w2 + self.GAP, w1=w1, w2=w2,
                                    gap=self.GAP, idx=a, txt1=self.pieces[a],
                                    txt2=self.pieces[a + 1], unify=0.0))
                elif ph < 0.75:
                    k = (ph - 0.35) / 0.40
                    gap = self.GAP * (1 - k)
                    out.append(dict(kind="pair", w=w1 + w2 + gap, w1=w1, w2=w2,
                                    gap=gap, idx=a, txt1=self.pieces[a],
                                    txt2=self.pieces[a + 1], unify=k))
                else:
                    k = (ph - 0.75) / 0.25
                    w = (w1 + w2) + (wm - (w1 + w2)) * k
                    out.append(dict(kind="merged", w=w, idx=a,
                                    txt=self.merge_result, k=k))
                i += 2
                continue
            out.append(dict(kind="one", w=self._wid(self.pieces[i]), idx=i,
                            txt=self.pieces[i]))
            i += 1

        # gán x và xuống dòng khi tràn
        x, row = float(self.PAD_X), 0
        maxw = self.w - self.PAD_X
        for b in out:
            if x + b["w"] > maxw and x > self.PAD_X:
                row += 1
                x = float(self.PAD_X)
            b["x"], b["row"] = x, row
            x += b["w"] + self.GAP
        self._rows = row + 1
        return out

    def frame(self) -> Image.Image:
        im = Image.new("RGBA", (self.w, self.h), (*BG, 255))
        d = ImageDraw.Draw(im, "RGBA")

        if not self.pieces:
            msg = "Huấn luyện rồi gõ văn bản để xem token"
            d.text(((self.w - d.textlength(msg, font=self.f)) / 2, self.h / 2 - 8),
                   msg, font=self.f, fill=TEXT)
            return im

        boxes = self._boxes()
        if self.caption:
            im.alpha_composite(self.cache_small.tile(self.caption[:110], TEXT),
                               (self.PAD_X, 3))

        block_h = self._rows * self.BOX_H + (self._rows - 1) * self.ROW_GAP
        # Neo dải gần phía trên chứ không căn giữa tuyệt đối: canvas cao tới
        # 700px mà chỉ có một hàng token thì căn giữa trông như trang bị trống
        # hoác. Khi dải dài nhiều hàng, giá trị căn giữa nhỏ hơn 84 nên vẫn
        # được dùng như cũ.
        y0 = max(24.0, min((self.h - block_h) / 2 + 4, 84.0))
        pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 9.0)

        for b in boxes:
            y = y0 + b["row"] * (self.BOX_H + self.ROW_GAP)
            x, kind = b["x"], b["kind"]

            if kind == "one":
                base = PALETTE[b["idx"] % len(PALETTE)]
                fill, border = base, _mix(base, TEXT_HI, 0.25)
                if self.highlight is not None and b["idx"] == self.highlight:
                    fill, border = _mix(base, TEAL, 0.4), TEAL
                self._box(im, d, x, y, b["w"], fill, border, b["txt"], b["idx"])

            elif kind == "pair":
                u = b["unify"]
                base = PALETTE[b["idx"] % len(PALETTE)]
                amb = _mix(base, AMBER, 0.30 + (pulse * 0.22 if u == 0 else 0.20))
                # khung bao trùm cả cặp, hiện dần → đọc ra "hai ô này sắp thành một"
                if u > 0:
                    d.rounded_rectangle([x - 3, y - 3, x + b["w"] + 3, y + self.BOX_H + 3],
                                        radius=10, fill=(*AMBER, int(26 * u)),
                                        outline=(*AMBER, int(210 * u)), width=2)
                self._box(im, d, x, y, b["w1"], amb, AMBER, b["txt1"], b["idx"])
                x2 = x + b["w1"] + b["gap"]
                self._box(im, d, x2, y, b["w2"], amb, AMBER, b["txt2"], b["idx"] + 1)

            else:  # merged
                k = b["k"]
                base = PALETTE[b["idx"] % len(PALETTE)]
                fill = _mix(_mix(base, AMBER, 0.42), _mix(base, TEAL, 0.5), k)
                self._box(im, d, x, y, b["w"], fill, _mix(AMBER, TEAL, k),
                          b["txt"], b["idx"], glow=1 - k)

        foot = self.h - self.cache_small.h - 2
        if self.merge_at >= 0 and self.phase < 0.75 and self.rank is not None:
            note = f"luật #{self.rank}  →  {self.merge_result}"
            im.alpha_composite(self.cache_small.tile(note, AMBER),
                               (self.PAD_X, foot))

        cnt = f"{len(self.pieces)} token"
        tile = self.cache_small.tile(cnt, TEAL)
        im.alpha_composite(tile, (self.w - tile.width - self.PAD_X, foot))
        return im

    def _box(self, im, d, x: float, y: float, w: float, fill, border,
             txt: str, idx: int, glow: float = 0.0) -> None:
        if glow > 0:
            d.rounded_rectangle([x - 4 * glow, y - 4 * glow,
                                 x + w + 4 * glow, y + self.BOX_H + 4 * glow],
                                radius=11, outline=(*AMBER, int(120 * glow)), width=2)
        d.rounded_rectangle([x, y, x + w, y + self.BOX_H], radius=7,
                            fill=(*fill, 235), outline=(*border, 255), width=2)
        tile = self.cache.tile(txt, TEXT_HI)
        if tile.width <= w - 4:
            im.alpha_composite(tile, (int(x + (w - tile.width) / 2),
                                      int(y + self.BOX_H / 2) - tile.height // 2))
        num = self.cache_small.tile(str(idx), (90, 105, 125))
        im.alpha_composite(num, (int(x) + 3, int(y + self.BOX_H) + 2))


# ==========================================================================
# Đường cong nén
# ==========================================================================


class MergeCurve:
    """
    Số token của corpus giảm dần qua từng lần gộp.

    Đường này gần như luôn cong xuống rồi phẳng ra. Đoạn phẳng nói lên điều
    quan trọng nhất khi chọn cỡ từ điển: **thêm luật gộp không còn giúp được
    gì nữa**. Cứ tăng vocab lên nữa chỉ tổ phình bảng nhúng của mô hình.
    """

    def __init__(self, width: int = 640, height: int = 260):
        self.f = _font(11)
        self.cache = _TextCache(self.f)
        self.resize(width, height)
        self.tokens: List[int] = []
        self.freqs: List[int] = []
        self.cursor: int = -1
        self._t0 = time.monotonic()

    def resize(self, width: int, height: int) -> None:
        self.w = max(300, int(width))
        self.h = max(160, int(height))

    def set_merges(self, merges) -> None:
        self.tokens = [m.corpus_tokens for m in merges]
        self.freqs = [m.freq for m in merges]
        self.cursor = -1
        self.cache.clear()
        self._t0 = time.monotonic()

    def clear(self) -> None:
        self.tokens = []
        self.freqs = []

    def frame(self) -> Image.Image:
        im = Image.new("RGBA", (self.w, self.h), (*BG, 255))
        d = ImageDraw.Draw(im, "RGBA")

        if len(self.tokens) < 2:
            msg = "Huấn luyện để xem corpus co lại"
            d.text(((self.w - d.textlength(msg, font=self.f)) / 2, self.h / 2 - 6),
                   msg, font=self.f, fill=TEXT)
            return im

        pl, pr, pt, pb = 56, 14, 24, 26
        gw, gh = self.w - pl - pr, self.h - pt - pb
        n = len(self.tokens)
        hi = max(self.tokens)
        lo = min(self.tokens)
        span = max(1, hi - lo)

        grow = min(1.0, (time.monotonic() - self._t0) / 0.8)
        grow = 1 - (1 - grow) ** 3
        shown = max(2, int(n * grow))

        for gy in range(5):
            y = pt + gh * gy / 4
            d.line([(pl, y), (pl + gw, y)], fill=(*LINE, 120), width=1)
            val = int(hi - span * gy / 4)
            tile = self.cache.tile(f"{val:,}", TEXT)
            im.alpha_composite(tile, (pl - tile.width - 6, int(y) - tile.height // 2))

        pts = [(pl + gw * i / (n - 1), pt + gh * (1 - (self.tokens[i] - lo) / span))
               for i in range(shown)]

        # vùng tô dưới đường
        poly = pts + [(pts[-1][0], pt + gh), (pts[0][0], pt + gh)]
        d.polygon(poly, fill=(*TEAL, 26))
        d.line(pts, fill=(*TEAL, 235), width=2)

        if 0 <= self.cursor < shown:
            x, y = pts[self.cursor]
            d.line([(x, pt), (x, pt + gh)], fill=(*AMBER, 130), width=1)
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(*AMBER, 245))
            lbl = f"#{self.cursor}  {self.tokens[self.cursor]:,} token  (cặp gặp {self.freqs[self.cursor]}×)"
            tile = self.cache.tile(lbl, AMBER)
            im.alpha_composite(tile, (int(min(x + 8, self.w - tile.width - 4)), int(pt + 2)))

        foot = self.h - self.cache.h - 1
        im.alpha_composite(self.cache.tile("token của corpus", TEXT), (pl, 4))
        im.alpha_composite(self.cache.tile("số luật gộp đã học →", TEXT), (pl, foot))

        drop = (hi - self.tokens[shown - 1]) / max(1, hi)
        tile = self.cache.tile(f"đã nén {drop * 100:.0f}%", TEAL)
        im.alpha_composite(tile, (self.w - tile.width - pr, foot))
        return im


# ==========================================================================
# So chi phí
# ==========================================================================


class CostBars:
    """
    Cùng một câu, các bộ mã hoá khác nhau → số token khác nhau.

    Đây là khung hình đắt nhất về mặt bài học, vì nó bác bỏ trực tiếp câu
    "tiếng Việt tốn token hơn tiếng Anh". Văn bản không đổi. Chỉ dữ liệu
    huấn luyện của bộ mã hoá đổi.
    """

    def __init__(self, width: int = 640, height: int = 260):
        self.f = _font(12)
        self.f_small = _font(10)
        self.cache = _TextCache(self.f)
        self.cache_small = _TextCache(self.f_small)
        self.resize(width, height)
        self.rows: List[Tuple[str, int, Tuple[int, int, int], str]] = []
        self.title = ""
        self._t0 = time.monotonic()

    def resize(self, width: int, height: int) -> None:
        self.w = max(300, int(width))
        self.h = max(150, int(height))

    def set_rows(self, rows: Sequence[Tuple[str, int, tuple, str]], title: str = "") -> None:
        self.rows = list(rows)
        self.title = title
        self.cache.clear()
        self.cache_small.clear()
        self._t0 = time.monotonic()

    def clear(self) -> None:
        self.rows = []

    def frame(self) -> Image.Image:
        im = Image.new("RGBA", (self.w, self.h), (*BG, 255))
        d = ImageDraw.Draw(im, "RGBA")

        if not self.rows:
            msg = "Bấm “So bộ mã hoá” để xem"
            d.text(((self.w - d.textlength(msg, font=self.f)) / 2, self.h / 2 - 6),
                   msg, font=self.f, fill=TEXT)
            return im

        if self.title:
            im.alpha_composite(self.cache_small.tile(self.title[:96], TEXT_HI), (12, 6))

        pad_l, pad_r = 132, 58
        top = 26
        n = len(self.rows)
        avail = self.h - top - 10
        rh = min(46.0, avail / n)
        # Hai thanh cao 46px trong khung cao 800px mà dồn hết lên đỉnh thì
        # trông như khung bị lỗi. Chặn trần chiều cao hàng rồi căn giữa cả khối.
        y_top = top + max(0.0, (avail - rh * n) / 2)
        gw = self.w - pad_l - pad_r
        hi = max(r[1] for r in self.rows) or 1

        age = time.monotonic() - self._t0
        for i, (label, value, col, note) in enumerate(self.rows):
            grow = max(0.0, min(1.0, (age - i * 0.08) / 0.4))
            grow = 1 - (1 - grow) ** 3
            y = y_top + i * rh
            bh = max(8.0, rh - 12)
            length = gw * (value / hi) * grow

            tile = self.cache.tile(label[:20], TEXT_HI)
            im.alpha_composite(tile, (12, int(y + bh / 2) - tile.height // 2))

            d.rounded_rectangle([pad_l, y, pad_l + max(length, 2), y + bh],
                                radius=4, fill=(*col, 225))
            if grow > 0.7:
                tile = self.cache.tile(f"{value}", col)
                im.alpha_composite(tile, (int(pad_l + length) + 8,
                                          int(y + bh / 2) - tile.height // 2))
                if note:
                    tile = self.cache_small.tile(note[:34], TEXT)
                    im.alpha_composite(tile, (12, int(y + bh) - 2))
        return im


# ==========================================================================
# Bộ chạy hoạt hình cho Tk
# ==========================================================================


class VizAnimator:
    FPS_MS = 33

    def __init__(self, widget, renderers):
        self.widget = widget
        self.renderers = list(renderers)
        self._job = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._tick()

    def stop(self) -> None:
        self._running = False
        if self._job is not None:
            try:
                self.widget.after_cancel(self._job)
            except Exception:
                pass
            self._job = None

    def _tick(self) -> None:
        if not self._running:
            return
        for renderer, sink in self.renderers:
            try:
                sink(renderer.frame())
            except Exception:
                pass
        self._job = self.widget.after(self.FPS_MS, self._tick)


class MergePlayer:
    """
    Phát lại chuỗi bước gộp trên TokenStrip, mỗi bước qua đủ 3 giai đoạn.

    Tách khỏi TokenStrip để phần vẽ vẫn thuần theo trạng thái — muốn tua tay
    thì gọi thẳng `strip.set_merge(..., phase=...)`.
    """

    def __init__(self, strip: TokenStrip, tok, on_done=None):
        self.strip = strip
        self.tok = tok
        self.on_done = on_done
        self.steps: List = []
        self.idx = 0
        self.t0 = 0.0
        self.speed = 1.0
        self.playing = False
        self.final_pieces: List[str] = []

    def load(self, steps: Sequence, final_ids: Sequence[int]) -> None:
        self.steps = list(steps)
        self.final_pieces = self.tok.token_pieces(final_ids)
        self.idx = 0
        self.playing = False

    def play(self) -> None:
        if not self.steps:
            return
        self.idx = 0
        self.t0 = time.monotonic()
        self.playing = True

    def stop(self) -> None:
        self.playing = False

    def tick(self) -> None:
        """Gọi mỗi khung hình từ luồng UI."""
        if not self.playing or not self.steps:
            return
        dur = 1.25 / max(0.2, self.speed)
        el = (time.monotonic() - self.t0) / dur
        i = int(el)
        ph = el - i

        if i >= len(self.steps):
            self.playing = False
            self.strip.set_tokens(
                self.final_pieces,
                f"xong — {len(self.final_pieces)} token sau {len(self.steps)} lần gộp")
            if self.on_done:
                self.on_done()
            return

        st = self.steps[i]
        self.idx = i
        pieces = self.tok.token_pieces(st.tokens_before)
        self.strip.set_merge(
            pieces, st.position, st.result, ph, st.rank,
            caption=f"bước {i + 1}/{len(self.steps)} · "
                    f"gộp {st.pair_display[0]} + {st.pair_display[1]}")
