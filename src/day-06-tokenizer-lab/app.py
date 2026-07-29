"""
Tokenizer Lab — BPE chạy từng bước, nhìn thấy được.
Chạy:  python app.py
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
from typing import Any, Dict, List, Optional, Tuple

import customtkinter as ctk
import tkinter as tk
from PIL import ImageTk
from tkinter import filedialog, messagebox

import bpe_core as B
import bpe_viz as V

APP = "Tokenizer Lab"
BG = "#0a0e16"
PANEL = "#111824"
SUNK = "#0b1018"
TEAL = "#5eead4"
TEAL_D = "#0d9488"
AMBER = "#fbbf24"
ROSE = "#fb7185"
MUTED = "#7f93ad"
LINE = "#2c3644"


# Cỡ chữ, gom hết ra đây cho dễ chỉnh.
FS_PANEL = 13     # 4 tab bên phải
FS_OUT = 12       # dòng thống kê dưới dải token
FS_NAV = 14       # nút và nhãn trong cột trái
FS_NAV_SM = 12    # dòng gợi ý nhỏ dưới mỗi nút
FS_SEC = 12       # nhãn nhóm (CORPUS, CỠ TỪ ĐIỂN…)
FS_STATS = 12     # khối số liệu sau khi huấn luyện

# Xếp theo thứ tự ưu tiên: mấy font đầu dựng dấu tiếng Việt rõ hơn Consolas.
# Dò xem máy có cái nào rồi mới lùi dần.
_MONO_PREFS = ("Cascadia Code", "Cascadia Mono", "JetBrains Mono",
               "Fira Code", "Consolas", "Menlo", "DejaVu Sans Mono")

# Font chữ thường cho cột trái. Segoe UI Variable Text là bản Windows 11 dựng
# nét mảnh và rõ hơn Segoe UI cũ ở cỡ nhỏ.
_UI_PREFS = ("Segoe UI Variable Text", "Segoe UI Variable Display",
             "Inter", "Segoe UI", "SF Pro Text", "Ubuntu", "Noto Sans")

_font_cache: Dict[str, str] = {}


def _pick(prefs: Tuple[str, ...], fallback: str) -> str:
    try:
        import tkinter.font as tkfont
        have = {f.lower() for f in tkfont.families()}
        for name in prefs:
            if name.lower() in have:
                return name
    except Exception:
        pass
    return fallback


def mono() -> str:
    if "mono" not in _font_cache:
        _font_cache["mono"] = _pick(
            _MONO_PREFS,
            "Consolas" if sys.platform.startswith("win")
            else "Menlo" if sys.platform == "darwin" else "DejaVu Sans Mono")
    return _font_cache["mono"]


def ui() -> str:
    if "ui" not in _font_cache:
        _font_cache["ui"] = _pick(
            _UI_PREFS,
            "Segoe UI" if sys.platform.startswith("win")
            else "SF Pro Text" if sys.platform == "darwin" else "Noto Sans")
    return _font_cache["ui"]


class TokLab(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{APP} — Byte-Pair Encoding từng bước")
        self._fit_to_screen(1460, 940, min_w=1000, min_h=600)
        self.configure(fg_color=BG)

        self.tok = B.BPETokenizer()
        self.tok_alt: Optional[B.BPETokenizer] = None   # bộ đối chứng, học corpus khác
        self.docs: List[Tuple[str, str]] = []
        self.busy = False
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self._photos: Dict[str, Any] = {}
        self._items: Dict[str, Any] = {}

        self.strip = V.TokenStrip(660, 250)
        self.curve = V.MergeCurve(600, 250)
        self.bars = V.CostBars(600, 250)
        self.player = V.MergePlayer(self.strip, self.tok, on_done=self._on_play_done)

        self._build_ui()
        self.anim = V.VizAnimator(self, [
            (self.strip, lambda im: self._blit("strip", im)),
            (self.curve, lambda im: self._blit("curve", im)),
            (self.bars, lambda im: self._blit("bars", im)),
        ])
        self.anim.start()
        self.after(33, self._tick_player)
        self.after(60, self._poll)
        self.load_sample()

    # ==================================================================
    # Giao diện
    # ==================================================================

    def _build_ui(self) -> None:
        # Cột giữa cũng cần sàn: nếu không, nội dung dài bên phải sẽ kéo hết
        # chỗ và ô nhập văn bản co lại còn vài chục pixel.
        self.grid_columnconfigure(1, weight=3, minsize=520)
        # minsize để 4 nhãn tab bên phải không bị cắt cụt khi cửa sổ co lại.
        # Lưu ý: grid_columnconfigure(minsize=) là API Tk thuần, tính bằng PIXEL
        # THẬT — CustomTkinter không nhân hệ số DPI vào đây như khi nó xử lý
        # geometry() hay width= của widget.
        self.grid_columnconfigure(2, weight=3, minsize=560)
        self.grid_rowconfigure(0, weight=1)

        # ---------------- cột trái ----------------
        # Nội dung nằm trong MỘT card, không pack thẳng vào khung cuộn.
        # Pack thẳng thì chữ dính sát hai mép, và thanh cuộn đè lên rìa phải —
        # nhìn như bị mất một khúc. Card lo phần chừa lề, khung cuộn chỉ lo
        # việc cuộn.
        scroll = ctk.CTkScrollableFrame(self, width=310, fg_color=BG,
                                        corner_radius=0)
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.grid_columnconfigure(0, weight=1)

        card = ctk.CTkFrame(scroll, fg_color=PANEL, corner_radius=12)
        card.pack(fill="both", expand=True, padx=(10, 6), pady=(10, 12))
        left = ctk.CTkFrame(card, fg_color="transparent")
        left.pack(fill="both", expand=True, padx=14, pady=12)

        ctk.CTkLabel(left, text="▚ " + APP,
                     font=ctk.CTkFont(family=ui(), size=21, weight="bold"),
                     text_color=TEAL).pack(anchor="w", pady=(2, 0))
        ctk.CTkLabel(left, text="BPE mức byte · tự huấn luyện",
                     font=ctk.CTkFont(family=ui(), size=FS_NAV_SM),
                     text_color=MUTED).pack(anchor="w", pady=(0, 6))

        self._sec(left, "CORPUS HUẤN LUYỆN")
        ctk.CTkButton(left, text="Mở tệp…", height=34, command=self.open_files,
                      font=ctk.CTkFont(family=ui(), size=FS_NAV),
                      fg_color="#1e2a3c", hover_color="#28374d").pack(fill="x")
        row = ctk.CTkFrame(left, fg_color="transparent")
        row.pack(fill="x", pady=(5, 0))
        for txt, fn in (("Mẫu VI+EN", self.load_sample),
                        ("Chỉ EN", self.load_en_only)):
            ctk.CTkButton(row, text=txt, height=30, command=fn,
                          fg_color="transparent", border_width=1, border_color=LINE,
                          text_color=MUTED, hover_color="#18202c",
                          font=ctk.CTkFont(family=ui(), size=FS_NAV_SM)).pack(
                              side="left", expand=True, fill="x", padx=(0, 4))
        self.lbl_docs = ctk.CTkLabel(left, text="",
                                     font=ctk.CTkFont(family=ui(), size=FS_NAV_SM),
                                     text_color=MUTED, anchor="w", justify="left",
                                     wraplength=250)
        self.lbl_docs.pack(fill="x", pady=(6, 0))

        self._sec(left, "CỠ TỪ ĐIỂN")
        self.v_vocab = ctk.IntVar(value=420)
        self._slider(left, "vocab", self.v_vocab, 300, 1200, 45, "")
        ctk.CTkLabel(left, text="256 byte đầu là cố định.\nphần dư ra chính là số luật gộp.",
                     font=ctk.CTkFont(family=ui(), size=FS_NAV_SM),
                     text_color="#5c7091", anchor="w", justify="left").pack(fill="x")

        ctk.CTkButton(left, text="⟳  HUẤN LUYỆN", height=44, command=self.train,
                      fg_color=TEAL_D, hover_color=TEAL, text_color="#03201c",
                      font=ctk.CTkFont(family=ui(), size=16, weight="bold")).pack(
                          fill="x", pady=(12, 0))
        self.prog = ctk.CTkProgressBar(left, height=4, progress_color=TEAL)
        self.prog.set(0)
        self.prog.pack(fill="x", pady=(6, 0))
        self.lbl_stats = ctk.CTkLabel(left, text="", anchor="w", justify="left",
                                      font=ctk.CTkFont(family=mono(), size=FS_STATS),
                                      text_color=MUTED)
        self.lbl_stats.pack(fill="x", pady=(6, 0))

        self._sec(left, "MÔ PHỎNG")
        self.v_speed = ctk.DoubleVar(value=1.0)
        self._slider(left, "tốc độ", self.v_speed, 0.3, 3.0, 27, "×", is_float=True)
        ctk.CTkLabel(left, text="Hoạt hình chạy đúng thứ tự luật\nmà bộ mã hoá thật sự áp.",
                     font=ctk.CTkFont(family=ui(), size=FS_NAV_SM),
                     text_color="#5c7091", anchor="w", justify="left").pack(
                         fill="x", pady=(2, 0))

        self._sec(left, "THÍ NGHIỆM")
        for txt, fn, tip in (
            ("So hai bộ mã hoá", self.compare_tokenizers,
             "cùng văn bản, hai corpus huấn luyện"),
            ("Chi phí VI vs EN", self.compare_languages,
             "câu song ngữ cùng nghĩa"),
            ("Đếm chữ 'r' trong strawberry", self.letter_demo,
             "vì sao mô hình đếm sai chữ cái"),
            ("Bẫy dấu cách", self.space_demo,
             "'token' và ' token' khác nhau"),
        ):
            ctk.CTkButton(left, text=txt, height=34, command=fn, anchor="w",
                          fg_color="transparent", border_width=1, border_color=LINE,
                          text_color="#c9d6e4", hover_color="#18202c",
                          font=ctk.CTkFont(family=ui(), size=FS_NAV)).pack(
                              fill="x", pady=(7, 0))
            ctk.CTkLabel(left, text="   " + tip,
                         font=ctk.CTkFont(family=ui(), size=FS_NAV_SM),
                         text_color="#5c7091", anchor="w",
                         wraplength=250, justify="left").pack(fill="x")
        ctk.CTkLabel(left, text="", height=4).pack()

        # ---------------- cột giữa ----------------
        mid = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        mid.grid(row=0, column=1, sticky="nsew")
        mid.grid_columnconfigure(0, weight=1)
        mid.grid_rowconfigure(1, weight=1)

        inp = ctk.CTkFrame(mid, fg_color=PANEL, corner_radius=10)
        inp.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        inp.grid_columnconfigure(0, weight=1)
        self.v_text = ctk.StringVar(value="Tiếng Việt có dấu")
        ent = ctk.CTkEntry(inp, textvariable=self.v_text, height=38, fg_color=SUNK,
                           border_color=LINE,
                           font=ctk.CTkFont(family=ui(), size=15),
                           placeholder_text="Gõ văn bản để cắt token…")
        ent.grid(row=0, column=0, sticky="ew", padx=(10, 6), pady=10)
        ent.bind("<Return>", lambda e: self.encode())
        ent.bind("<KeyRelease>", lambda e: self.encode(live=True))
        ctk.CTkButton(inp, text="Cắt", width=70, height=38, command=self.encode,
                      fg_color="#1e2a3c", hover_color="#28374d",
                      font=ctk.CTkFont(family=ui(), size=14)).grid(
                          row=0, column=1, padx=(0, 10), pady=10)

        strip_wrap = ctk.CTkFrame(mid, fg_color=PANEL, corner_radius=10)
        strip_wrap.grid(row=1, column=0, sticky="nsew", padx=12, pady=6)
        strip_wrap.grid_columnconfigure(0, weight=1)
        strip_wrap.grid_rowconfigure(0, weight=1)
        self.cv_strip = tk.Canvas(strip_wrap, bg=BG, highlightthickness=0, bd=0)
        self.cv_strip.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.cv_strip.bind("<Configure>",
                           lambda e: self.strip.resize(e.width, e.height))

        # Nút chạy nằm chung hàng với ◀ ▶: cùng là điều khiển phát lại, mà để
        # nó ở hàng trên thì ô nhập văn bản chỉ còn khoảng 200px.
        step = ctk.CTkFrame(mid, fg_color=PANEL, corner_radius=10)
        step.grid(row=2, column=0, sticky="ew", padx=12, pady=(6, 6))
        step.grid_columnconfigure(2, weight=1)
        ctk.CTkButton(step, text="◀", width=44, height=32, command=lambda: self.step(-1),
                      fg_color="transparent", border_width=1, border_color=LINE,
                      text_color=MUTED, hover_color="#18202c").grid(
                          row=0, column=0, padx=(10, 5), pady=(9, 0))
        ctk.CTkButton(step, text="▶", width=44, height=32, command=lambda: self.step(1),
                      fg_color="transparent", border_width=1, border_color=LINE,
                      text_color=MUTED, hover_color="#18202c").grid(
                          row=0, column=1, padx=(0, 10), pady=(9, 0))
        self.btn_play = ctk.CTkButton(step, text="▶ Chạy mô phỏng", width=168, height=32,
                                      command=self.play,
                                      fg_color=TEAL_D, hover_color=TEAL,
                                      text_color="#03201c",
                                      font=ctk.CTkFont(family=ui(), size=14,
                                                       weight="bold"))
        self.btn_play.grid(row=0, column=3, padx=(8, 10), pady=(9, 0))
        # Nhãn xuống hàng riêng: chen chung hàng với ba nút thì chỉ còn ~90px,
        # đủ hiện mỗi chữ đầu rồi cụt.
        self.lbl_step = ctk.CTkLabel(step, text="chưa có bước nào", text_color=MUTED,
                                     anchor="w",
                                     font=ctk.CTkFont(family=mono(), size=FS_OUT))
        self.lbl_step.grid(row=1, column=0, columnspan=4, sticky="ew",
                           padx=12, pady=(2, 8))

        self.lbl_out = ctk.CTkLabel(mid, text="", text_color=MUTED, anchor="w",
                                    font=ctk.CTkFont(family=mono(), size=FS_OUT),
                                    justify="left")
        self.lbl_out.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 10))

        # ---------------- cột phải ----------------
        right = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        right.grid(row=0, column=2, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)

        self.tabs = ctk.CTkTabview(right, fg_color=PANEL, corner_radius=10,
                                   segmented_button_selected_color=TEAL_D,
                                   segmented_button_selected_hover_color=TEAL)
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=(0, 12), pady=12)

        t = self.tabs.add("Nén")
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(0, weight=1)
        self.cv_curve = tk.Canvas(t, bg=BG, highlightthickness=0, bd=0)
        self.cv_curve.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.cv_curve.bind("<Configure>", lambda e: self.curve.resize(e.width, e.height))

        t = self.tabs.add("Chi phí")
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(0, weight=1)
        self.cv_bars = tk.Canvas(t, bg=BG, highlightthickness=0, bd=0)
        self.cv_bars.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.cv_bars.bind("<Configure>", lambda e: self.bars.resize(e.width, e.height))

        self.txt_rules = self._textbox(self.tabs.add("Luật gộp"))
        self.txt_lab = self._textbox(self.tabs.add("Thí nghiệm"))

        self.lbl_status = ctk.CTkLabel(right, text="", text_color=MUTED, anchor="w",
                                       font=ctk.CTkFont(size=11))
        self.lbl_status.grid(row=1, column=0, sticky="ew", padx=(0, 12), pady=(0, 8))

    def _fit_to_screen(self, want_w: int, want_h: int,
                       min_w: int, min_h: int) -> None:
        """
        Đặt kích thước cửa sổ nhưng không cho vượt quá màn hình.

        CustomTkinter NHÂN chuỗi geometry với hệ số DPI: trên màn hình 150%,
        geometry("1460x940") cho ra cửa sổ 2190x1410 px thật. Máy 1707x1067 sẽ
        mất hẳn phần đáy và mép phải ra ngoài màn hình — trông y như giao diện
        bị thiếu mất một khúc. Nên phải quy ngược về đơn vị logic rồi mới kẹp.

        minsize() cũng bị nhân y hệt, nên đừng đặt cứng 1180x780.
        """
        try:
            scaling = float(ctk.ScalingTracker.get_window_scaling(self))
        except Exception:
            scaling = 1.0
        scaling = scaling or 1.0

        # chừa chỗ cho thanh taskbar và viền cửa sổ
        avail_w = (self.winfo_screenwidth() - 80) / scaling
        avail_h = (self.winfo_screenheight() - 120) / scaling

        w = max(min_w, min(want_w, int(avail_w)))
        h = max(min_h, min(want_h, int(avail_h)))
        self.geometry(f"{w}x{h}")
        self.minsize(min(min_w, w), min(min_h, h))

    def _sec(self, parent, text: str) -> None:
        ctk.CTkLabel(parent, text=text, anchor="w", text_color="#6b81a0",
                     font=ctk.CTkFont(family=ui(), size=FS_SEC,
                                      weight="bold")).pack(fill="x", pady=(18, 6))

    def _slider(self, parent, label, var, lo, hi, steps, unit, is_float=False):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=(4, 0))
        ctk.CTkLabel(row, text=label, font=ctk.CTkFont(family=ui(), size=FS_NAV_SM),
                     text_color=MUTED).pack(side="left")
        val = ctk.CTkLabel(row, text="", text_color=TEAL,
                           font=ctk.CTkFont(family=mono(), size=FS_NAV_SM))
        val.pack(side="right")

        def fmt(v):
            return f"{float(v):.1f}{unit}" if is_float else f"{int(float(v))}{unit}"

        val.configure(text=fmt(var.get()))
        ctk.CTkSlider(parent, from_=lo, to=hi, number_of_steps=steps, variable=var,
                      height=14, button_color=TEAL, progress_color=TEAL_D,
                      command=lambda v: val.configure(text=fmt(v))).pack(fill="x")

    def _textbox(self, parent):
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)
        # width/height phải đặt NHỎ. tk.Text mặc định là 80x24 KÝ TỰ, và grid
        # cấp chỗ theo kích thước tự nhiên trước rồi mới chia phần dư theo
        # weight — nên một Text mặc định trong tab bên phải sẽ đòi ~900px và
        # bóp cột giữa lại còn đúng cái ô nhập cụt ngủn.
        tb = tk.Text(parent, bg=SUNK, fg="#d5dde6", font=(mono(), FS_PANEL),
                     width=20, height=6,
                     relief="flat", wrap="word", padx=10, pady=8,
                     spacing1=1, spacing3=2,
                     borderwidth=0, highlightthickness=0, state="disabled")
        tb.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        sb = ctk.CTkScrollbar(parent, command=tb.yview, width=12)
        sb.grid(row=0, column=1, sticky="ns", pady=4)
        tb.configure(yscrollcommand=sb.set)
        tb.tag_config("hi", foreground=TEAL)
        tb.tag_config("warn", foreground=ROSE)
        tb.tag_config("amber", foreground=AMBER)
        tb.tag_config("dim", foreground=MUTED)
        tb.tag_config("head", foreground=TEAL, font=(mono(), FS_PANEL, "bold"))
        return tb

    def _blit(self, key: str, pil_img) -> None:
        canvas = {"strip": self.cv_strip, "curve": self.cv_curve,
                  "bars": self.cv_bars}[key]
        photo = ImageTk.PhotoImage(pil_img)
        self._photos[key] = photo
        item = self._items.get(key)
        if item is None:
            self._items[key] = canvas.create_image(0, 0, anchor="nw", image=photo)
        else:
            canvas.itemconfigure(item, image=photo)

    def _status(self, text: str) -> None:
        self.lbl_status.configure(text=text)

    def _set(self, tb, body: str) -> None:
        tb.configure(state="normal")
        tb.delete("1.0", "end")
        tb.insert("1.0", body)
        tb.configure(state="disabled")

    # ==================================================================
    # Corpus
    # ==================================================================

    def load_sample(self) -> None:
        self.docs = B.sample_corpus()
        self._after_load("mẫu song ngữ VI + EN")

    def load_en_only(self) -> None:
        self.docs = [("mau-tieng-anh.txt", B.SAMPLE_EN.strip())]
        self._after_load("CHỈ tiếng Anh — huấn luyện rồi gõ tiếng Việt để xem nó vỡ")

    def open_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Chọn tệp văn bản",
            filetypes=[("Văn bản", "*.txt *.md *.py *.json *.csv"), ("Tất cả", "*.*")])
        if not paths:
            return
        docs, errs = [], []
        for p in paths:
            try:
                for enc in ("utf-8", "utf-8-sig", "latin-1"):
                    try:
                        with open(p, encoding=enc) as f:
                            docs.append((os.path.basename(p), f.read()))
                        break
                    except UnicodeDecodeError:
                        continue
            except Exception as exc:
                errs.append(f"{os.path.basename(p)}: {exc}")
        if docs:
            self.docs = docs
            self._after_load("tệp của bạn")
        if errs:
            messagebox.showwarning(APP, "\n".join(errs))

    def _after_load(self, note: str) -> None:
        total = sum(len(d[1]) for d in self.docs)
        self.lbl_docs.configure(
            text=f"{len(self.docs)} tệp · {total:,} ký tự\n{note}")
        self.tok = B.BPETokenizer()
        self.player.tok = self.tok
        self.curve.clear()
        self.strip.set_tokens([])
        self._status("Đã nạp corpus. Bấm HUẤN LUYỆN.")

    # ==================================================================
    # Huấn luyện
    # ==================================================================

    def train(self) -> None:
        if not self.docs or self.busy:
            return
        self.busy = True
        self.prog.configure(mode="indeterminate")
        self.prog.start()
        self._status("Đang đếm cặp và gộp…")
        # Tk KHÔNG an toàn với đa luồng: gọi self.v_vocab.get() bên trong luồng
        # phụ sẽ ném RuntimeError "main thread is not in main loop". Đọc sẵn ở
        # đây — luồng UI — rồi truyền giá trị thuần vào worker.
        vocab = int(self.v_vocab.get())
        texts = [d[1] for d in self.docs]
        threading.Thread(target=self._worker_train, args=(texts, vocab),
                         daemon=True).start()

    def _worker_train(self, texts: List[str], vocab: int) -> None:
        try:
            tok = B.BPETokenizer()
            tok.train(texts, vocab_size=vocab,
                      progress=lambda a, b: self.q.put(("prog", a, b)))
            self.q.put(("trained", tok))
        except Exception:
            self.q.put(("error", traceback.format_exc(limit=3)))

    # ==================================================================
    # Mã hoá
    # ==================================================================

    def encode(self, live: bool = False) -> None:
        if not self.tok.trained:
            if not live:
                messagebox.showinfo(APP, "Chưa huấn luyện. Bấm HUẤN LUYỆN trước.")
            return
        text = self.v_text.get()
        if not text.strip():
            self.strip.set_tokens([])
            return
        self.player.stop()
        ids = self.tok.encode(text)
        self.strip.set_tokens(
            self.tok.token_pieces(ids),
            f"«{text[:52]}» → {len(ids)} token")
        self._show_out(text, ids)
        self._prep_steps(text)

    def _show_out(self, text: str, ids: List[int]) -> None:
        n_chars = len(B.normalize_nfc(text))
        n_bytes = len(B.normalize_nfc(text).encode("utf-8"))
        ok = self.tok.decode(ids) == B.normalize_nfc(text)
        # Giữ mỗi dòng NGẮN: cột giữa chỉ vừa khoảng 53 ký tự ở cỡ chữ này,
        # dài hơn là bị cắt cụt ngay mép phải mà không có dấu hiệu gì.
        lines = [f"{n_chars} ký tự · {n_bytes} byte · {len(ids)} token · "
                 f"{n_chars / max(1, len(ids)):.2f} ký tự/tok",
                 f"id: {ids[:8]}{' …' if len(ids) > 8 else ''}"]
        # Giải mã ngược luôn phải khớp — BPE không mất mát. Chỉ báo khi HỎNG,
        # in "khớp: có" ở mọi lần gõ chỉ tổ chiếm chỗ.
        if not ok:
            lines.append("⚠ giải mã ngược KHÔNG khớp — có lỗi trong từ điển")
        self.lbl_out.configure(text="\n".join(lines))

    def _prep_steps(self, text: str) -> None:
        """Chuẩn bị vết gộp cho mảnh ĐẦU TIÊN — hoạt hình chạy trên một mảnh."""
        pieces = B.pretokenize(B.normalize_nfc(text))
        if not pieces:
            self.player.steps = []
            return
        piece = max(pieces, key=len)   # chọn mảnh dài nhất, nhiều bước gộp nhất
        ids, steps = self.tok.encode_trace(piece)
        self.player.load(steps, ids)
        self.cur_piece = piece
        # Nhãn này chia chỗ với nút chạy nên phải ngắn; hai nút ◀ ▶ đứng ngay
        # cạnh rồi, không cần nhắc "để tua tay" nữa.
        self.lbl_step.configure(text=f"«{piece}» · {len(steps)} bước gộp")

    def play(self) -> None:
        if not self.player.steps:
            self._status("Không có bước gộp nào — mảnh này đã là một token sẵn.")
            return
        self.player.speed = float(self.v_speed.get())
        self.player.play()
        self.btn_play.configure(text="■ Dừng", command=self.stop_play)

    def stop_play(self) -> None:
        self.player.stop()
        self.btn_play.configure(text="▶ Chạy mô phỏng", command=self.play)

    def _on_play_done(self) -> None:
        self.btn_play.configure(text="▶ Chạy mô phỏng", command=self.play)

    def step(self, delta: int) -> None:
        """Tua tay từng bước — hữu ích khi muốn dừng lại soi kỹ một lần gộp."""
        if not self.player.steps:
            return
        self.player.stop()
        self.btn_play.configure(text="▶ Chạy mô phỏng", command=self.play)
        self.player.idx = max(0, min(len(self.player.steps) - 1,
                                     self.player.idx + delta))
        st = self.player.steps[self.player.idx]
        self.strip.set_merge(
            self.tok.token_pieces(st.tokens_before), st.position, st.result,
            0.55, st.rank,
            caption=f"bước {self.player.idx + 1}/{len(self.player.steps)} · "
                    f"gộp {st.pair_display[0]} + {st.pair_display[1]}")
        self.curve.cursor = st.rank
        self.lbl_step.configure(
            text=f"bước {self.player.idx + 1}/{len(self.player.steps)} · "
                 f"luật #{st.rank} · {st.pair_display[0]}+{st.pair_display[1]} → {st.result}")

    def _tick_player(self) -> None:
        self.player.tick()
        if self.player.playing and self.player.steps:
            i = self.player.idx
            st = self.player.steps[i]
            self.curve.cursor = st.rank
            self.lbl_step.configure(
                text=f"bước {i + 1}/{len(self.player.steps)} · luật #{st.rank}")
        self.after(33, self._tick_player)

    # ==================================================================
    # Thí nghiệm
    # ==================================================================

    def _need_trained(self) -> bool:
        if not self.tok.trained:
            messagebox.showinfo(APP, "Chưa huấn luyện. Bấm HUẤN LUYỆN trước.")
            return False
        return True

    def compare_tokenizers(self) -> None:
        """Cùng văn bản, hai corpus huấn luyện khác nhau."""
        if not self._need_trained() or self.busy:
            return
        self.busy = True
        self._status("Đang huấn luyện bộ đối chứng (chỉ tiếng Anh)…")
        vocab = int(self.v_vocab.get())      # đọc trên luồng UI, xem _worker_train
        threading.Thread(target=self._worker_compare, args=(vocab,),
                         daemon=True).start()

    def _worker_compare(self, vocab: int) -> None:
        try:
            alt = B.BPETokenizer()
            alt.train([B.SAMPLE_EN], vocab_size=vocab)
            self.q.put(("compared", alt))
        except Exception:
            self.q.put(("error", traceback.format_exc(limit=3)))

    def _render_compare(self, alt: B.BPETokenizer) -> None:
        self.tok_alt = alt
        text = self.v_text.get().strip() or "Tiếng Việt có dấu"
        a_ids, b_ids = alt.encode(text), self.tok.encode(text)

        self.bars.set_rows([
            ("học chỉ EN", len(a_ids), V.ROSE, "dấu vỡ thành byte trần"),
            ("corpus của bạn", len(b_ids), V.TEAL, "gộp được cả cụm"),
        ], title=f"«{text[:40]}» — cùng văn bản, hai bộ mã hoá")
        self.tabs.set("Chi phí")

        L: List[str] = []
        L.append("CÙNG MỘT VĂN BẢN, HAI BỘ MÃ HOÁ\n")
        L.append(f"văn bản: «{text}»\n")
        L.append(f"bộ học CHỈ tiếng Anh : {len(a_ids):>3} token")
        L.append(f"  {alt.token_pieces(a_ids)}\n")
        L.append(f"bộ học corpus của bạn: {len(b_ids):>3} token")
        L.append(f"  {self.tok.token_pieces(b_ids)}\n")
        if b_ids:
            L.append(f"chênh lệch: {len(a_ids) / max(1, len(b_ids)):.2f}×\n")
        L.append("Văn bản không đổi. Ngôn ngữ không đổi.")
        L.append("Chỉ dữ liệu huấn luyện của bộ mã hoá đổi.\n")
        L.append("Đây là lý do tiếng Việt đắt trên các mô hình thương mại:")
        L.append("corpus của chúng thiên về tiếng Anh, chứ không phải vì")
        L.append("bản thân tiếng Việt tốn kém.")
        self._set(self.txt_lab, "\n".join(L))

    def compare_languages(self) -> None:
        if not self._need_trained():
            return
        rows = B.compare_languages(self.tok)
        tv = sum(v.tokens for v, _ in rows)
        te = sum(e.tokens for _, e in rows)

        self.bars.set_rows([
            ("tiếng Việt", tv, V.AMBER, f"{sum(v.utf8_bytes for v,_ in rows)} byte UTF-8"),
            ("tiếng Anh", te, V.BLUE, f"{sum(e.utf8_bytes for _,e in rows)} byte UTF-8"),
        ], title="4 câu song ngữ cùng nghĩa — tổng token")
        self.tabs.set("Chi phí")

        L = ["CHI PHÍ TOKEN — CÂU SONG NGỮ CÙNG NGHĨA\n"]
        L.append(f"{'':4}{'ký tự':>7}{'byte':>7}{'token':>7}{'ký tự/tok':>11}")
        for vi, en in rows:
            for r in (vi, en):
                L.append(f"{r.label:<4}{r.chars:>7}{r.utf8_bytes:>7}"
                         f"{r.tokens:>7}{r.chars_per_token:>11.2f}")
            L.append(f"     «{vi.text[:46]}»")
            L.append(f"     VI/EN = {vi.tokens / max(1, en.tokens):.2f}×\n")
        L.append(f"TỔNG: VI {tv} token · EN {te} token = {tv / max(1, te):.2f}×\n")
        L.append("Lưu ý cách đọc con số này:")
        L.append("tỉ lệ phụ thuộc corpus bạn vừa huấn luyện, KHÔNG phải")
        L.append("thuộc tính cố định của tiếng Việt. Nạp corpus “Chỉ EN”,")
        L.append("huấn luyện lại rồi chạy lại nút này để thấy nó đổi hẳn.")
        self._set(self.txt_lab, "\n".join(L))
        self.tabs.set("Thí nghiệm")

    def letter_demo(self) -> None:
        if not self._need_trained():
            return
        L = ["VÌ SAO MÔ HÌNH ĐẾM SAI CHỮ CÁI\n"]
        for word, letter in (("strawberry", "r"), ("nghiêng", "n"),
                             ("Mississippi", "s")):
            r = B.letter_alignment(self.tok, word, letter)
            L.append(f"«{word}» — đếm chữ '{letter}'")
            L.append(f"  cắt thành {r['n_tokens']} token: {r['tokens']}")
            L.append(f"  số '{letter}' thật: {r['true_count']}")
            L.append(f"  nằm rải trong token: {r['per_token']}\n")
        L.append("Mô hình không nhìn thấy chữ cái, nó chỉ thấy id token.")
        L.append("Muốn đếm chữ 'r', nó phải NHỚ được token nào chứa mấy chữ 'r' —")
        L.append("thông tin không hề có trong đầu vào. Nó phải suy ra gián tiếp")
        L.append("từ những gì đã đọc, nên sai là chuyện bình thường.\n")
        L.append("Đây cũng là lý do đếm ký tự, đảo chữ, hay chơi chữ theo")
        L.append("từng chữ cái là nhóm việc mô hình ngôn ngữ vốn dĩ yếu.")
        self._set(self.txt_lab, "\n".join(L))
        self.tabs.set("Thí nghiệm")

    def space_demo(self) -> None:
        if not self._need_trained():
            return
        L = ["BẪY DẤU CÁCH\n"]
        L.append("Khoảng trắng đứng trước được tính vào token của từ theo sau.")
        L.append("Nên đây là ba chuỗi khác nhau với bộ mã hoá:\n")
        for s in ["token", " token", "  token", "Token", "TOKEN"]:
            ids = self.tok.encode(s)
            L.append(f"  {s!r:<12} → {len(ids)} token: {self.tok.token_pieces(ids)}")
        L.append("")
        for s in ["xin chào", "xin  chào", "Xin chào"]:
            ids = self.tok.encode(s)
            L.append(f"  {s!r:<12} → {len(ids)} token: {self.tok.token_pieces(ids)}")
        L.append("\nHệ quả thực tế: thêm hay bớt một dấu cách trong prompt có thể")
        L.append("làm đổi hẳn dãy token đưa vào mô hình. Cắt chuỗi ở giữa một")
        L.append("token cũng vậy — đó là lý do prompt bị cắt ngang hay cho ra")
        L.append("kết quả lạ.")
        self._set(self.txt_lab, "\n".join(L))
        self.tabs.set("Thí nghiệm")

    # ==================================================================
    # Vòng lặp nhận kết quả
    # ==================================================================

    def _poll(self) -> None:
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]

                if kind == "prog":
                    pass  # thanh chạy kiểu indeterminate, không cần cập nhật

                elif kind == "trained":
                    self.tok = msg[1]
                    self.player.tok = self.tok
                    self.busy = False
                    # phải trả về determinate trước khi set(), nếu không thanh
                    # vẫn chạy kiểu con thoi và set() không có tác dụng
                    self.prog.stop()
                    self.prog.configure(mode="determinate")
                    self.prog.set(1)
                    s = self.tok.stats
                    self.lbl_stats.configure(
                        text=f"{s.merges} luật gộp · vocab {s.vocab_size}\n"
                             f"corpus {s.n_bytes:,} byte\n"
                             f"token {s.tokens_start:,} → {s.tokens_end:,}\n"
                             f"nén {s.compression:.2f}×")
                    self.curve.set_merges(self.tok.merges)
                    self._fill_rules()
                    self.encode()
                    self._status(f"Xong: {s.merges} luật gộp, nén {s.compression:.2f}×")

                elif kind == "compared":
                    self.busy = False
                    self._render_compare(msg[1])
                    self._status("Đã so hai bộ mã hoá.")

                elif kind == "error":
                    self.busy = False
                    self.prog.stop()
                    self.prog.configure(mode="determinate")
                    self.prog.set(0)
                    self._status("Lỗi — xem hộp thoại.")
                    messagebox.showerror(APP, msg[1])
        except queue.Empty:
            pass
        self.after(60, self._poll)

    def _fill_rules(self) -> None:
        tb = self.txt_rules
        tb.configure(state="normal")
        tb.delete("1.0", "end")
        tb.insert("end", f"{len(self.tok.merges)} luật gộp, theo thứ tự học được.\n"
                         "Thứ tự này cũng là thứ tự áp lúc mã hoá.\n\n", "dim")
        for m in self.tok.merges:
            tb.insert("end", f"#{m.rank:<4}", "dim")
            tb.insert("end", f"{m.rule:<30}", "hi")
            tb.insert("end", f" gặp {m.freq}×\n", "dim")
        tb.configure(state="disabled")

    def destroy(self) -> None:
        self.anim.stop()
        super().destroy()


def main() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    TokLab().mainloop()


if __name__ == "__main__":
    main()
