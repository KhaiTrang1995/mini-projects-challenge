"""
ScanDoc - công cụ OCR tài liệu có hiệu ứng quét.

Giao diện dùng chung design tokens với landing page `index.html` của repo
(xem theme.py), có công tắc sáng/tối và xuất thẳng ra .md / HTML khổ A4.

Chạy:  python app.py
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from typing import List, Optional

import customtkinter as ctk
import numpy as np
import tkinter as tk
from PIL import Image, ImageGrab, ImageTk
from tkinter import filedialog, messagebox

import exporters as ex
import ocr_core as core
import theme
from scan_anim import ScanAnimator, ScanRenderer, fit_image

APP_NAME = "ScanDoc"

MODES = {
    "Văn bản": "document",
    "Tài liệu toán": "math",
    "Bản vẽ / đồ thị": "drawing",
}

# nhãn rút gọn cho nút bấm — khung chọn chế độ chỉ rộng chưa tới 100px mỗi ô
MODE_LABELS = {
    "Văn bản": "Văn bản",
    "Tài liệu toán": "Toán",
    "Bản vẽ / đồ thị": "Bản vẽ",
}

SUN = "☀"
MOON = "☾"

DOC_EXT = core.IMAGE_EXT | {".pdf"}


class ScanDocApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{APP_NAME} — OCR tài liệu")
        self.geometry("1340x840")
        self.minsize(1060, 680)
        self.configure(fg_color=theme.C["bg"])

        # trạng thái
        self.pages: List[np.ndarray] = []
        self.page_idx = 0
        self.results: List[Optional[core.PageResult]] = []
        self.src_path = ""
        self.renderer: Optional[ScanRenderer] = None
        self.disp_scale = 1.0  # gốc -> hiển thị
        self.disp_off = (0, 0)  # lệch trên canvas
        self._photo = None
        self._img_id = None
        self._sel_rect = None
        self._sel_start = None
        self.pick_mode = False
        self.busy = False
        self.out_dir = ex.default_output_dir()

        self.engine: Optional[core.TextEngine] = None
        self.latex: Optional[core.LatexEngine] = None
        self.q: "queue.Queue[tuple]" = queue.Queue()

        self._init_fonts()
        self._build_ui()
        # bind_all để Ctrl+V ăn ở mọi widget; paste_image tự nhường lại cho ô
        # văn bản khi con trỏ đang nằm trong đó.
        self.bind_all("<Control-v>", self.paste_image)
        self.bind_all("<Control-V>", self.paste_image)
        self.animator = ScanAnimator(self, self._show_frame, self._on_anim_done)
        self.after(80, self._poll)
        self._set_status("Sẵn sàng — mở ảnh/PDF, hoặc bấm Ctrl+V để dán ảnh từ clipboard.")
        threading.Thread(target=self._warmup, daemon=True).start()

    # ==================================================================
    # Giao diện
    # ==================================================================

    def _init_fonts(self) -> None:
        disp, body, mono = theme.family("display"), theme.family("body"), theme.family("mono")
        self.f_brand = ctk.CTkFont(family=disp, size=23, weight="bold")
        self.f_h = ctk.CTkFont(family=disp, size=15, weight="bold")
        self.f_btn = ctk.CTkFont(family=body, size=13, weight="bold")
        self.f_body = ctk.CTkFont(family=body, size=13)
        self.f_small = ctk.CTkFont(family=body, size=12)
        self.f_tiny = ctk.CTkFont(family=body, size=11)
        self.f_eyebrow = ctk.CTkFont(family=mono, size=10, weight="bold")
        self.f_mono = ctk.CTkFont(family=mono, size=13)
        self.f_mono_s = ctk.CTkFont(family=mono, size=11)

    # --- widget dựng sẵn theo phong cách landing page --------------------

    def _btn_primary(self, parent, text, cmd, height=44, font=None):
        return ctk.CTkButton(
            parent, text=text, height=height, command=cmd,
            font=font or self.f_btn, corner_radius=theme.RADIUS_S,
            fg_color=theme.C["accent"], hover_color=theme.C["accent_hover"],
            text_color=theme.C["accent_ink"],
        )

    def _btn_ghost(self, parent, text, cmd, height=32, width=None, font=None):
        kw = {"width": width} if width else {}
        return ctk.CTkButton(
            parent, text=text, height=height, command=cmd,
            font=font or self.f_small, corner_radius=theme.RADIUS_S,
            fg_color="transparent", border_width=1,
            border_color=theme.C["line_strong"], text_color=theme.C["text_muted"],
            hover_color=theme.C["hover_soft"], **kw,
        )

    def _build_mode_switch(self, parent):
        """
        Nhóm nút chọn chế độ, dựng tay thay cho CTkSegmentedButton: widget gốc
        chỉ có một `text_color` dùng chung, nên ở theme sáng chữ bị chìm hẳn vào
        nền accent. Tự dựng thì mỗi trạng thái có cặp nền/chữ riêng.
        """
        box = ctk.CTkFrame(parent, fg_color=theme.C["surface_2"],
                           corner_radius=theme.RADIUS_S)
        box.grid_columnconfigure(tuple(range(len(MODES))), weight=1, uniform="mode")
        self.mode_btns = {}
        for i, name in enumerate(MODES):
            # width nhỏ để grid được phép co nút lại; pack/expand thì không co
            # xuống dưới bề rộng tự nhiên nên nút cuối bị đẩy ra ngoài khung.
            b = ctk.CTkButton(
                box, text=MODE_LABELS[name], width=10, height=30,
                font=self.f_tiny, corner_radius=theme.RADIUS_S - 2,
                command=lambda n=name: self.set_mode(n),
            )
            b.grid(row=0, column=i, sticky="ew", padx=3, pady=3)
            self.mode_btns[name] = b
        self.set_mode(self.mode_var.get(), notify=False)
        return box

    def set_mode(self, name: str, notify: bool = True) -> None:
        self.mode_var.set(name)
        for n, b in self.mode_btns.items():
            on = n == name
            b.configure(
                fg_color=theme.C["accent"] if on else "transparent",
                text_color=theme.C["accent_ink"] if on else theme.C["text_muted"],
                hover_color=theme.C["accent_hover"] if on else theme.C["hover_soft"],
            )
        if notify:
            self._on_mode_change(name)

    def _eyebrow(self, parent, row: int, text: str, sticky: str = "ew") -> None:
        ctk.CTkLabel(
            parent, text=text, font=self.f_eyebrow,
            text_color=theme.C["text_dim"], anchor="w",
        ).grid(row=row, column=0, sticky=sticky, padx=20, pady=(18, 7))

    def _build_ui(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---------------- sidebar ----------------
        side = ctk.CTkFrame(self, width=320, corner_radius=0,
                            fg_color=theme.C["surface"])
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1)

        head = ctk.CTkFrame(side, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=20, pady=(22, 6))
        head.grid_columnconfigure(0, weight=1)
        brand = ctk.CTkFrame(head, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(brand, text="◲ " + APP_NAME, font=self.f_brand,
                     text_color=theme.C["accent"]).pack(anchor="w")
        ctk.CTkLabel(brand, text="RapidOCR · quét tài liệu", font=self.f_small,
                     text_color=theme.C["text_muted"]).pack(anchor="w")
        self.btn_theme = ctk.CTkButton(
            head, text=SUN if theme.is_dark() else MOON, width=34, height=34,
            command=self.toggle_theme, font=self.f_body,
            corner_radius=theme.RADIUS_S, fg_color="transparent", border_width=1,
            border_color=theme.C["line_strong"], text_color=theme.C["text_muted"],
            hover_color=theme.C["hover_soft"],
        )
        self.btn_theme.grid(row=0, column=1, sticky="ne")

        files = ctk.CTkFrame(side, fg_color="transparent")
        files.grid(row=1, column=0, sticky="ew", padx=20, pady=(16, 4))
        self._btn_primary(files, "Mở tệp…", self.open_file, height=38).pack(fill="x")
        self._btn_ghost(files, "Mở thư mục ảnh…", self.open_folder).pack(fill="x", pady=(7, 0))

        self._eyebrow(side, 2, "CHẾ ĐỘ")
        self.mode_var = ctk.StringVar(value="Văn bản")
        self._build_mode_switch(side).grid(row=3, column=0, sticky="ew", padx=20)

        self._eyebrow(side, 4, "TUỲ CHỌN")
        opt = ctk.CTkFrame(side, fg_color="transparent")
        opt.grid(row=5, column=0, sticky="ew", padx=20)
        self.opt_multi = ctk.BooleanVar(value=False)
        self.opt_enh = ctk.BooleanVar(value=True)
        self.opt_deskew = ctk.BooleanVar(value=True)
        self.opt_image = ctk.BooleanVar(value=False)
        for var, label in (
            (self.opt_multi, "Quét đa hướng (chữ dọc)"),
            (self.opt_enh, "Tăng cường ảnh"),
            (self.opt_deskew, "Tự khử nghiêng"),
            (self.opt_image, "Kèm ảnh trang khi xuất"),
        ):
            ctk.CTkCheckBox(
                opt, text=label, variable=var, font=self.f_small,
                checkbox_width=18, checkbox_height=18, corner_radius=5,
                fg_color=theme.C["accent"], hover_color=theme.C["accent_hover"],
                border_color=theme.C["line_strong"], text_color=theme.C["text"],
                checkmark_color=theme.C["accent_ink"],
            ).pack(anchor="w", pady=4)

        thr_row = ctk.CTkFrame(opt, fg_color="transparent")
        thr_row.pack(fill="x", pady=(12, 0))
        ctk.CTkLabel(thr_row, text="Ngưỡng tin cậy", font=self.f_small,
                     text_color=theme.C["text_muted"]).pack(side="left")
        self.thr_var = ctk.DoubleVar(value=0.50)
        self.thr_lbl = ctk.CTkLabel(thr_row, text="0.50", font=self.f_mono_s,
                                    text_color=theme.C["accent"])
        self.thr_lbl.pack(side="right")
        ctk.CTkSlider(
            opt, from_=0.2, to=0.9, variable=self.thr_var, height=16,
            button_color=theme.C["accent"], button_hover_color=theme.C["accent_hover"],
            progress_color=theme.C["accent"], fg_color=theme.C["surface_2"],
            command=lambda v: self.thr_lbl.configure(text=f"{float(v):.2f}"),
        ).pack(fill="x", pady=(2, 0))

        # danh sách trang
        self._eyebrow(side, 6, "TRANG", sticky="nsew")
        self.page_list = ctk.CTkScrollableFrame(
            side, fg_color=theme.C["bg_elevated"], label_text="",
            corner_radius=theme.RADIUS_S,
        )
        self.page_list.grid(row=7, column=0, sticky="nsew", padx=20, pady=(0, 10))
        side.grid_rowconfigure(7, weight=1)

        # nút chạy
        run = ctk.CTkFrame(side, fg_color="transparent")
        run.grid(row=8, column=0, sticky="ew", padx=20, pady=(0, 18))
        self.btn_scan = self._btn_primary(
            run, "⟐  QUÉT & OCR", self.scan_current, height=48,
            font=ctk.CTkFont(family=theme.family("display"), size=15, weight="bold"),
        )
        self.btn_scan.pack(fill="x")
        self.btn_all = self._btn_ghost(run, "Quét toàn bộ trang", self.scan_all, height=31)
        self.btn_all.pack(fill="x", pady=(7, 0))
        self.prog = ctk.CTkProgressBar(
            run, height=4, corner_radius=2,
            progress_color=theme.C["accent"], fg_color=theme.C["surface_2"],
        )
        self.prog.set(0)
        self.prog.pack(fill="x", pady=(12, 0))

        # ---------------- khu vực chính ----------------
        main = ctk.CTkFrame(self, fg_color=theme.C["bg"], corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=3)
        main.grid_rowconfigure(1, weight=2)

        top = ctk.CTkFrame(main, fg_color=theme.C["bg_elevated"],
                           corner_radius=theme.RADIUS_M, border_width=1,
                           border_color=theme.C["line"])
        top.grid(row=0, column=0, sticky="nsew", padx=16, pady=(16, 8))
        top.grid_rowconfigure(1, weight=1)
        top.grid_columnconfigure(0, weight=1)

        bar = ctk.CTkFrame(top, fg_color="transparent", height=42)
        bar.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 0))
        self.lbl_file = ctk.CTkLabel(bar, text="Chưa có tài liệu", font=self.f_small,
                                     text_color=theme.C["text_muted"], anchor="w")
        self.lbl_file.pack(side="left")
        self.btn_pick = self._btn_ghost(
            bar, "✎ Chọn vùng công thức", self.toggle_pick, height=29, width=176
        )
        self.btn_pick.pack(side="right")
        self._btn_ghost(
            bar, "📋 Dán ảnh  ·  Ctrl+V", self.paste_image, height=29, width=158
        ).pack(side="right", padx=(0, 8))

        self.canvas = tk.Canvas(top, bg=theme.solid("canvas_bg"),
                                highlightthickness=0, bd=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=14, pady=14)
        self.canvas.bind("<Configure>", lambda e: self._refit())
        self.canvas.bind("<ButtonPress-1>", self._sel_press)
        self.canvas.bind("<B1-Motion>", self._sel_drag)
        self.canvas.bind("<ButtonRelease-1>", self._sel_release)

        # ---------------- kết quả ----------------
        self.tabs = ctk.CTkTabview(
            main, fg_color=theme.C["bg_elevated"], corner_radius=theme.RADIUS_M,
            border_width=1, border_color=theme.C["line"],
            segmented_button_fg_color=theme.C["surface"],
            segmented_button_selected_color=theme.C["accent"],
            segmented_button_selected_hover_color=theme.C["accent_hover"],
            segmented_button_unselected_color=theme.C["surface"],
            segmented_button_unselected_hover_color=theme.C["hover_soft"],
            text_color=theme.C["text"],
        )
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=16, pady=(8, 6))
        self.boxes_txt = {}
        for name in ("Văn bản", "Markdown", "LaTeX", "JSON"):
            tab = self.tabs.add(name)
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)
            tb = ctk.CTkTextbox(
                tab, font=self.f_mono, wrap="word", border_width=0,
                corner_radius=theme.RADIUS_S,
                fg_color=theme.C["code_bg"], text_color=theme.C["code_fg"],
                scrollbar_button_color=theme.C["surface_2"],
                scrollbar_button_hover_color=theme.C["line_strong"],
            )
            tb.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
            self.boxes_txt[name] = tb

        foot = ctk.CTkFrame(main, fg_color="transparent", height=36)
        foot.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 12))
        self.lbl_status = ctk.CTkLabel(foot, text="", font=self.f_small,
                                       text_color=theme.C["text_muted"], anchor="w")
        self.lbl_status.pack(side="left")

        # xuất: HTML A4 là nút nổi bật vì đó là đường ra PDF nhanh nhất
        self.btn_html = ctk.CTkButton(
            foot, text="⤓ HTML A4", width=104, height=30, command=self.export_html,
            font=self.f_small, corner_radius=theme.RADIUS_S,
            fg_color=theme.C["accent_soft"], hover_color=theme.C["surface_2"],
            text_color=theme.C["accent"], border_width=1,
            border_color=theme.C["accent"],
        )
        self.btn_html.pack(side="right", padx=(7, 0))
        for text, cmd, w in (
            ("⤓ .md", self.export_md, 78),
            ("Lưu…", self.save_result, 70),
            ("Chép", self.copy_result, 70),
            ("📂", self.open_out_dir, 40),
        ):
            self._btn_ghost(foot, text, cmd, height=30, width=w).pack(
                side="right", padx=(7, 0)
            )

    def _set_status(self, text: str) -> None:
        self.lbl_status.configure(text=text)

    def _on_mode_change(self, value: str) -> None:
        if MODES[value] == "drawing":
            self.opt_multi.set(True)
            self.opt_deskew.set(False)
            self.opt_image.set(True)  # bản vẽ: xuất mà thiếu hình thì vô nghĩa
        elif MODES[value] == "math":
            self.opt_multi.set(False)
            self.opt_deskew.set(True)
        else:
            self.opt_image.set(False)

    def toggle_theme(self) -> None:
        dark = not theme.is_dark()
        ctk.set_appearance_mode("dark" if dark else "light")
        self.btn_theme.configure(text=SUN if dark else MOON)
        self.canvas.configure(bg=theme.solid("canvas_bg"))
        self._refit()  # dựng lại renderer để vệt quét đổi theo màu accent mới

    # ==================================================================
    # Nạp tài liệu
    # ==================================================================

    def open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn tài liệu",
            filetypes=[
                ("Tài liệu", "*.pdf *.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("Tất cả", "*.*"),
            ],
        )
        if path:
            self._load([path])

    def open_folder(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục ảnh")
        if not folder:
            return
        files = sorted(
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in core.IMAGE_EXT
        )
        if not files:
            messagebox.showinfo(APP_NAME, "Thư mục không có ảnh nào phù hợp.")
            return
        self._load(files)

    def _load(self, paths: List[str]) -> None:
        try:
            pages: List[np.ndarray] = []
            for p in paths:
                pages.extend(core.load_pages(p))
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return
        self._set_pages(pages, paths[0], os.path.basename(paths[0]))

    def _set_pages(self, pages: List[np.ndarray], src_path: str, label: str) -> None:
        """Đặt bộ trang đang làm việc. `src_path` chỉ dùng để đặt tên file xuất ra."""
        self.pages = pages
        self.results = [None] * len(pages)
        self.src_path = src_path
        self.page_idx = 0
        self.lbl_file.configure(text=f"{label} · {len(pages)} trang")
        self._rebuild_page_list()
        self._show_page(0)
        self._set_status(f"Đã nạp {len(pages)} trang. Chọn chế độ rồi bấm QUÉT & OCR.")

    def paste_image(self, event=None):
        """
        Ctrl+V — nhận ảnh đang nằm trong clipboard (ảnh chụp màn hình, ảnh copy
        từ trình duyệt…), hoặc file ảnh/PDF được copy trong Explorer/Finder.
        """
        # Đang gõ trong ô văn bản thì để Tk dán chữ như bình thường.
        if isinstance(self.focus_get(), (tk.Text, tk.Entry)):
            return
        if self.busy:
            self._set_status("Đang quét — đợi xong rồi hãy dán ảnh mới.")
            return

        try:
            data = ImageGrab.grabclipboard()
        except Exception as exc:  # Linux thiếu xclip/wl-paste thì rơi vào đây
            self._set_status(f"Không đọc được clipboard: {exc}")
            return

        # Copy file trong trình quản lý tệp -> Pillow trả về danh sách đường dẫn.
        if isinstance(data, list):
            paths = [p for p in data if os.path.splitext(p)[1].lower() in DOC_EXT]
            if paths:
                self._load(paths)
                return
            self._set_status("Clipboard có tệp nhưng không phải ảnh hoặc PDF.")
            return

        if isinstance(data, Image.Image):
            rgb = np.array(data.convert("RGB"))
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            name = "anh-dan-" + time.strftime("%H%M%S")
            self._set_pages([bgr], name + ".png", name)
            self._set_status(
                f"Đã dán ảnh {bgr.shape[1]}×{bgr.shape[0]}px từ clipboard. "
                "Bấm QUÉT & OCR."
            )
            return

        self._set_status("Clipboard không có ảnh — copy một ảnh rồi bấm Ctrl+V.")
        return "break"

    def _rebuild_page_list(self) -> None:
        for w in self.page_list.winfo_children():
            w.destroy()
        self.page_btns = []
        for i in range(len(self.pages)):
            b = ctk.CTkButton(
                self.page_list, text=f"Trang {i + 1}", height=30, anchor="w",
                font=self.f_small, corner_radius=6, fg_color="transparent",
                text_color=theme.C["text"], hover_color=theme.C["hover_soft"],
                command=lambda i=i: self._show_page(i),
            )
            b.pack(fill="x", pady=1)
            self.page_btns.append(b)
        self._mark_pages()

    def _mark_pages(self) -> None:
        for i, b in enumerate(getattr(self, "page_btns", [])):
            done = self.results[i] is not None
            b.configure(
                text=("✓ " if done else "   ") + f"Trang {i + 1}",
                fg_color=theme.C["accent_soft"] if i == self.page_idx else "transparent",
                text_color=theme.C["accent"] if done else theme.C["text"],
            )

    # ==================================================================
    # Hiển thị
    # ==================================================================

    def _show_page(self, idx: int) -> None:
        if not self.pages or self.busy:
            return
        self.page_idx = max(0, min(idx, len(self.pages) - 1))
        self._refit()
        self._mark_pages()
        self._fill_tabs(self.results[self.page_idx])

    def _refit(self) -> None:
        if not self.pages:
            return
        cw = max(self.canvas.winfo_width() - 8, 60)
        ch = max(self.canvas.winfo_height() - 8, 60)
        img = self.pages[self.page_idx]
        pil, s = fit_image(img, cw, ch)
        self.disp_scale = s
        self.renderer = ScanRenderer(pil, theme.SCAN_ACCENT, theme.SCAN_WARM)
        res = self.results[self.page_idx]
        if res is not None:
            self.renderer.set_boxes(res.boxes, s)
            self._show_frame(self.renderer.final())
        else:
            self._show_frame(self.renderer.idle())

    def _show_frame(self, pil_img) -> None:
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        ox = max(0, (cw - pil_img.width) // 2)
        oy = max(0, (ch - pil_img.height) // 2)
        self.disp_off = (ox, oy)
        self._photo = ImageTk.PhotoImage(pil_img)
        if self._img_id is None:
            self._img_id = self.canvas.create_image(ox, oy, anchor="nw", image=self._photo)
        else:
            self.canvas.itemconfigure(self._img_id, image=self._photo)
            self.canvas.coords(self._img_id, ox, oy)

    def _fill_tabs(self, res: Optional[core.PageResult]) -> None:
        data = {"Văn bản": "", "Markdown": "", "LaTeX": "", "JSON": ""}
        if res is not None:
            title = f"{os.path.basename(self.src_path)} — trang {self.page_idx + 1}"
            data = {
                "Văn bản": core.to_text(res),
                "Markdown": ex.page_to_markdown(res, title),
                "LaTeX": core.to_latex_only(res) or "(không phát hiện công thức nào)",
                "JSON": core.to_json(res),
            }
        for k, tb in self.boxes_txt.items():
            tb.delete("1.0", "end")
            tb.insert("1.0", data[k])

    # ==================================================================
    # Chọn vùng công thức bằng chuột
    # ==================================================================

    def toggle_pick(self) -> None:
        self.pick_mode = not self.pick_mode
        self.btn_pick.configure(
            border_color=theme.C["accent"] if self.pick_mode else theme.C["line_strong"],
            text_color=theme.C["accent"] if self.pick_mode else theme.C["text_muted"],
        )
        self.canvas.configure(cursor="crosshair" if self.pick_mode else "")
        self._set_status(
            "Kéo chuột để khoanh công thức cần nhận dạng."
            if self.pick_mode else "Đã tắt chế độ chọn vùng."
        )

    def _sel_press(self, ev) -> None:
        if not self.pick_mode or self.busy:
            return
        self._sel_start = (ev.x, ev.y)
        if self._sel_rect:
            self.canvas.delete(self._sel_rect)
        self._sel_rect = self.canvas.create_rectangle(
            ev.x, ev.y, ev.x, ev.y, outline=theme.solid("warm"), width=2, dash=(5, 3)
        )

    def _sel_drag(self, ev) -> None:
        if self._sel_rect and self._sel_start:
            x0, y0 = self._sel_start
            self.canvas.coords(self._sel_rect, x0, y0, ev.x, ev.y)

    def _sel_release(self, ev) -> None:
        if not (self.pick_mode and self._sel_start) or self.busy:
            return
        x0, y0 = self._sel_start
        self._sel_start = None
        ox, oy = self.disp_off
        s = self.disp_scale or 1.0
        img = self.pages[self.page_idx]
        h, w = img.shape[:2]
        rx0 = int(max(0, min(x0, ev.x) - ox) / s)
        ry0 = int(max(0, min(y0, ev.y) - oy) / s)
        rx1 = int(max(0, max(x0, ev.x) - ox) / s)
        ry1 = int(max(0, max(y0, ev.y) - oy) / s)
        rx1, ry1 = min(rx1, w), min(ry1, h)
        if rx1 - rx0 < 12 or ry1 - ry0 < 8:
            self._set_status("Vùng chọn quá nhỏ.")
            return
        crop = img[ry0:ry1, rx0:rx1].copy()
        self._set_status("Đang nhận dạng công thức…")
        self.prog.configure(mode="indeterminate")
        self.prog.start()
        threading.Thread(
            target=self._worker_latex,
            args=(crop, (rx0, ry0, rx1, ry1)),
            daemon=True,
        ).start()

    # ==================================================================
    # Luồng nền
    # ==================================================================

    def _warmup(self) -> None:
        try:
            self.engine = core.make_engine()  # đổi bằng biến môi trường SCANDOC_ENGINE
            self.q.put(("status", f"Engine sẵn sàng ({self.engine.flavor})."))
        except Exception as exc:
            self.q.put(("error", str(exc)))

    def scan_current(self) -> None:
        self._scan([self.page_idx])

    def scan_all(self) -> None:
        self._scan(list(range(len(self.pages))))

    def _scan(self, indices: List[int]) -> None:
        if not self.pages:
            messagebox.showinfo(APP_NAME, "Chưa có tài liệu nào được mở.")
            return
        if self.busy:
            return
        if self.engine is None:
            self._set_status("Engine đang khởi động, đợi một chút…")
            return

        self.busy = True
        self.btn_scan.configure(state="disabled", text="ĐANG QUÉT…")
        self.prog.configure(mode="indeterminate")
        self.prog.start()

        mode = MODES[self.mode_var.get()]
        # Đọc hết tuỳ chọn NGAY TẠI ĐÂY, trên luồng UI. Biến Tk không an toàn
        # đa luồng: chạm vào từ luồng nền sẽ ném "main thread is not in main
        # loop" — lúc được lúc không, tuỳ thời điểm.
        opts = dict(
            multi_angle=bool(self.opt_multi.get()),
            deskew=bool(self.opt_deskew.get()),
            enhance=bool(self.opt_enh.get()),
            text_score=float(self.thr_var.get()),
        )
        if self.renderer:
            self.animator.start(self.renderer)

        threading.Thread(
            target=self._worker, args=(indices, mode, opts), daemon=True
        ).start()

    def _worker(self, indices: List[int], mode: str, opts: dict) -> None:
        try:
            if mode == "math" and self.latex is None:
                try:
                    self.latex = core.LatexEngine()
                except core.EngineError as exc:
                    self.q.put(("status", str(exc).splitlines()[0]))

            for n, i in enumerate(indices, 1):
                res = core.run_page(
                    self.pages[i],
                    self.engine,
                    mode=mode,
                    latex_engine=self.latex if mode == "math" else None,
                    **opts,
                )
                self.q.put(("page", i, res))
                if len(indices) > 1:
                    self.q.put(("status", f"Đã xong {n}/{len(indices)} trang"))
            self.q.put(("done", mode))
        except Exception:
            self.q.put(("error", traceback.format_exc(limit=3)))

    def _worker_latex(self, crop: np.ndarray, rect) -> None:
        try:
            if self.latex is None:
                self.latex = core.LatexEngine()
            tex = self.latex(crop)
            self.q.put(("latex", tex, rect))
        except Exception as exc:
            self.q.put(("error", str(exc)))

    # ==================================================================
    # Vòng lặp nhận kết quả (chạy trên luồng UI)
    # ==================================================================

    def _poll(self) -> None:
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]

                if kind == "status":
                    self._set_status(msg[1])

                elif kind == "page":
                    _, i, res = msg
                    self.results[i] = res
                    if i == self.page_idx and self.renderer:
                        self.renderer.set_boxes(res.boxes, self.disp_scale)
                    self._mark_pages()

                elif kind == "done":
                    self._finish_scan(msg[1])

                elif kind == "latex":
                    _, tex, rect = msg
                    self.prog.stop()
                    self.prog.set(0)
                    if tex:
                        tb = self.boxes_txt["LaTeX"]
                        cur = tb.get("1.0", "end").strip()
                        if cur.startswith("("):
                            tb.delete("1.0", "end")
                            cur = ""
                        tb.insert("end", ("\n\n" if cur else "") + f"$$\n{tex}\n$$")
                        self.tabs.set("LaTeX")
                        self._set_status("Đã nhận dạng công thức.")
                        self._append_formula_box(tex, rect)
                    else:
                        self._set_status("Không đọc được công thức trong vùng đã chọn.")

                elif kind == "error":
                    self.prog.stop()
                    self.prog.set(0)
                    self.busy = False
                    self.btn_scan.configure(state="normal", text="⟐  QUÉT & OCR")
                    self._set_status("Lỗi — xem hộp thoại.")
                    messagebox.showerror(APP_NAME, msg[1])
        except queue.Empty:
            pass
        self.after(60, self._poll)

    def _append_formula_box(self, tex: str, rect) -> None:
        """Thêm công thức chọn tay vào kết quả trang hiện tại."""
        res = self.results[self.page_idx]
        if res is None:
            res = core.PageResult(
                [], self.pages[self.page_idx].shape[1], self.pages[self.page_idx].shape[0]
            )
            self.results[self.page_idx] = res
        x0, y0, x1, y1 = rect
        poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        res.boxes = [b for b in res.boxes if core._iou(b, core.Box(poly)) < 0.4]
        res.boxes.append(core.Box(poly, tex, 0.95, kind="formula"))
        if self.renderer:
            self.renderer.set_boxes(res.boxes, self.disp_scale)
            self._show_frame(self.renderer.final())
        self._mark_pages()

    def _finish_scan(self, mode: str) -> None:
        self.prog.stop()
        self.prog.set(1)
        self.busy = False
        self.btn_scan.configure(state="normal", text="⟐  QUÉT & OCR")
        self.animator.finish()  # để vệt quét chạy hết lượt rồi dừng
        res = self.results[self.page_idx]
        self._fill_tabs(res)
        if res is not None:
            n_f = sum(1 for b in res.boxes if b.kind == "formula")
            extra = f", {n_f} công thức" if n_f else ""
            note = f" · {res.note}" if res.note else ""
            self._set_status(
                f"Xong: {len(res.boxes)} vùng chữ{extra} · {res.elapsed:.2f}s{note}"
            )

    def _on_anim_done(self) -> None:
        self.prog.set(0)

    # ==================================================================
    # Xuất
    # ==================================================================

    def _current_tab_text(self) -> str:
        return self.boxes_txt[self.tabs.get()].get("1.0", "end").rstrip()

    def _stem(self) -> str:
        return os.path.splitext(os.path.basename(self.src_path or "ket-qua"))[0]

    def _doc_meta(self) -> dict:
        return {
            "title": self._stem(),
            "source": os.path.basename(self.src_path) if self.src_path else "",
            "pages": sum(1 for r in self.results if r is not None),
            "mode": self.mode_var.get(),
            "footer": f"{APP_NAME} · OCR offline",
        }

    def _have_results(self) -> bool:
        if any(r is not None for r in self.results):
            return True
        messagebox.showinfo(APP_NAME, "Chưa có trang nào được quét.")
        return False

    def copy_result(self) -> None:
        txt = self._current_tab_text()
        if not txt:
            return
        self.clipboard_clear()
        self.clipboard_append(txt)
        self._set_status("Đã chép vào clipboard.")

    def save_result(self) -> None:
        """Lưu đúng nội dung tab đang mở, tự chọn nơi lưu."""
        txt = self._current_tab_text()
        if not txt:
            messagebox.showinfo(APP_NAME, "Chưa có kết quả để lưu.")
            return
        tab = self.tabs.get()
        ext = {"Văn bản": ".txt", "Markdown": ".md", "LaTeX": ".tex", "JSON": ".json"}[tab]
        path = filedialog.asksaveasfilename(
            defaultextension=ext,
            initialdir=self.out_dir,
            initialfile=f"{self._stem()}-trang{self.page_idx + 1}{ext}",
            filetypes=[(tab, f"*{ext}"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        ex.write_text(path, txt)
        self._set_status(f"Đã lưu: {os.path.basename(path)}")

    def _export_shape(self):
        """
        (kèm ảnh, xuất dạng bảng) — bản vẽ thì hình mới là nội dung, chữ chỉ là
        kích thước rời rạc nên gộp thành đoạn văn là vô nghĩa.
        """
        with_img = bool(self.opt_image.get())
        return with_img, MODES[self.mode_var.get()] == "drawing"

    def export_md(self) -> None:
        """Xuất toàn bộ trang đã quét thành một file .md trong thư mục kết quả."""
        if not self._have_results():
            return
        with_img, as_table = self._export_shape()
        stem = self._stem()
        names = (ex.save_page_images(self.results, self.pages, self.out_dir, stem)
                 if with_img else [])
        md = ex.document_to_markdown(self.results, self._doc_meta(),
                                     image_names=names, table=as_table)
        path = ex.write_text(ex.unique_path(self.out_dir, stem, ".md"), md)
        extra = f" (+{len(names)} ảnh)" if names else ""
        self._set_status(f"Đã xuất Markdown → {os.path.basename(path)}{extra}")

    def export_html(self) -> None:
        """Xuất HTML khổ A4 rồi mở bằng trình duyệt để Ctrl+P ra PDF."""
        if not self._have_results():
            return
        with_img, as_table = self._export_shape()
        doc = ex.document_to_html(
            self.results, self._doc_meta(),
            images=self.pages if with_img else None, table=as_table,
        )
        path = ex.write_text(ex.unique_path(self.out_dir, self._stem() + "-a4", ".html"), doc)
        self._set_status(f"Đã xuất HTML A4 → {os.path.basename(path)} (đang mở trình duyệt…)")
        try:
            webbrowser.open(f"file:///{os.path.abspath(path).replace(os.sep, '/')}")
        except Exception:
            pass

    def open_out_dir(self) -> None:
        """Mở thư mục chứa kết quả xuất."""
        os.makedirs(self.out_dir, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(self.out_dir)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.run(["open", self.out_dir], check=False)
            else:
                subprocess.run(["xdg-open", self.out_dir], check=False)
        except Exception as exc:
            messagebox.showinfo(APP_NAME, f"Thư mục kết quả:\n{self.out_dir}\n\n({exc})")


def main() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    app = ScanDocApp()
    app.mainloop()


if __name__ == "__main__":
    main()
