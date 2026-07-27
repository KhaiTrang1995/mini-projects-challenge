"""
theme.py - Design tokens của ScanDoc.

Lấy nguyên bảng màu / bán kính / typography từ landing page `index.html` ở gốc
repo để app desktop và web dùng chung một ngôn ngữ thiết kế.

Mỗi token là cặp (light, dark) — đúng định dạng màu mà CustomTkinter hiểu, nên
gán thẳng vào widget là tự đổi theo appearance mode.
"""

from __future__ import annotations

from typing import Dict, Tuple

import customtkinter as ctk

Pair = Tuple[str, str]  # (light, dark)

# ---------------------------------------------------------------------------
# Bảng màu — trùng với :root / [data-theme="dark"] trong index.html.
# Các token gốc dùng rgba() được quy đổi sẵn sang hex đặc vì Tk không có alpha.
# ---------------------------------------------------------------------------

C: Dict[str, Pair] = {
    "bg": ("#fffcf9", "#0c0f14"),
    "bg_elevated": ("#ffffff", "#12161d"),
    "surface": ("#f3efe8", "#171c24"),
    "surface_2": ("#e8e2d8", "#1e2530"),
    "text": ("#1e293b", "#e8ecf1"),
    "text_muted": ("#64748b", "#93a0b0"),
    "text_dim": ("#8b94a3", "#6b7583"),
    "line": ("#ece9e7", "#252932"),          # --line
    "line_strong": ("#dedcda", "#30343b"),   # --line-strong
    "accent": ("#0d6e6e", "#3dbdb5"),
    "accent_hover": ("#0a5757", "#5dcec7"),
    "accent_soft": ("#e7eeeb", "#172a2f"),   # --accent-soft trên nền bg
    "accent_ink": ("#f4fffe", "#061413"),
    "warm": ("#ff8c42", "#e8955c"),
    "warm_soft": ("#fdefe4", "#241a12"),
    "good": ("#2f6b3a", "#6dba7a"),
    "info": ("#2a4f8f", "#7aa2e8"),
    "wip": ("#b45309", "#fbbf24"),
    # riêng của app
    "canvas_bg": ("#efeae2", "#0a0d12"),
    "code_bg": ("#ffffff", "#0d1117"),
    "code_fg": ("#1e293b", "#d5dde6"),
    "hover_soft": ("#eae5dd", "#1d232c"),
}

RADIUS_S = 8
RADIUS_M = 14
RADIUS_L = 20

# Font trên web (Space Grotesk / Instrument Sans / IBM Plex Mono) hiếm khi có
# sẵn trong hệ thống, nên xếp hàng dự phòng theo đúng thứ tự của CSS.
_DISPLAY = ("Space Grotesk", "Instrument Sans", "Segoe UI Semibold", "Segoe UI",
            "SF Pro Display", "DejaVu Sans")
_BODY = ("Instrument Sans", "Segoe UI Variable Text", "Segoe UI", "SF Pro Text",
         "DejaVu Sans")
_MONO = ("IBM Plex Mono", "Cascadia Code", "Cascadia Mono", "Consolas", "Menlo",
         "DejaVu Sans Mono")

_font_cache: Dict[str, str] = {}


def _pick_family(candidates: Tuple[str, ...], fallback: str) -> str:
    """Chọn font đầu tiên thật sự có trong hệ thống (cần Tk root đã tồn tại)."""
    try:
        import tkinter.font as tkfont

        available = {f.lower() for f in tkfont.families()}
    except Exception:
        return fallback
    for name in candidates:
        if name.lower() in available:
            return name
    return fallback


def family(role: str) -> str:
    """role: "display" | "body" | "mono". Kết quả được cache."""
    if role not in _font_cache:
        table = {
            "display": (_DISPLAY, "Segoe UI"),
            "body": (_BODY, "Segoe UI"),
            "mono": (_MONO, "Consolas"),
        }
        cands, fb = table.get(role, (_BODY, "Segoe UI"))
        _font_cache[role] = _pick_family(cands, fb)
    return _font_cache[role]


# ---------------------------------------------------------------------------
# Truy cập màu ở dạng đơn (cho tk.Canvas và PIL — hai chỗ không hiểu cặp màu)
# ---------------------------------------------------------------------------


def is_dark() -> bool:
    return ctk.get_appearance_mode().lower() == "dark"


def solid(name: str) -> str:
    return C[name][1 if is_dark() else 0]


def rgb(name: str) -> Tuple[int, int, int]:
    h = solid(name).lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _hex_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


# Hiệu ứng quét luôn vẽ trên nền ảnh đã bị dim tối, nên nó dùng cố định biến thể
# accent tươi (bản dark) ở cả hai theme — bản light quá sẫm, nhìn không ra vệt sáng.
SCAN_ACCENT: Tuple[int, int, int] = _hex_rgb(C["accent"][1])
SCAN_WARM: Tuple[int, int, int] = _hex_rgb(C["warm"][1])


def mix(name: str, other: str, t: float) -> Tuple[int, int, int]:
    """Trộn hai token theo tỉ lệ t (0 = name, 1 = other)."""
    a, b = rgb(name), rgb(other)
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]
