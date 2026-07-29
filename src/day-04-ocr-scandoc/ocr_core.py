"""
ocr_core.py - Lõi xử lý OCR cho ScanDoc.

Bọc RapidOCR (nhiều phiên bản API khác nhau), thêm:
  - tiền xử lý ảnh cho tài liệu scan / bản vẽ kỹ thuật
  - OCR đa hướng (0/90/180/270) rồi gộp lại  -> đọc được chữ dọc trên bản vẽ
  - nhận dạng công thức toán -> LaTeX (rapid_latex_ocr)
  - sắp xếp lại theo thứ tự đọc, xuất text / markdown / json
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Cấu trúc dữ liệu
# --------------------------------------------------------------------------


@dataclass
class Box:
    """Một vùng đã nhận dạng, toạ độ luôn quy về ảnh GỐC."""

    poly: np.ndarray  # (4, 2) float32
    text: str = ""
    score: float = 0.0
    kind: str = "text"  # "text" | "formula"
    angle: int = 0  # góc phát hiện được: 0 / 90 / 180 / 270

    @property
    def rect(self) -> Tuple[float, float, float, float]:
        x, y = self.poly[:, 0], self.poly[:, 1]
        return float(x.min()), float(y.min()), float(x.max()), float(y.max())

    @property
    def cx(self) -> float:
        x0, _, x1, _ = self.rect
        return (x0 + x1) / 2.0

    @property
    def cy(self) -> float:
        _, y0, _, y1 = self.rect
        return (y0 + y1) / 2.0

    @property
    def w(self) -> float:
        x0, _, x1, _ = self.rect
        return x1 - x0

    @property
    def h(self) -> float:
        _, y0, _, y1 = self.rect
        return y1 - y0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "kind": self.kind,
            "angle": self.angle,
            "poly": [[round(float(a), 1), round(float(b), 1)] for a, b in self.poly],
        }


@dataclass
class PageResult:
    boxes: List[Box] = field(default_factory=list)
    width: int = 0
    height: int = 0
    elapsed: float = 0.0
    note: str = ""
    # Engine kiểu VLM (xem engine_lightonocr.py) trả thẳng markdown và KHÔNG có
    # toạ độ, nên `boxes` sẽ rỗng. Exporters ưu tiên dùng trường này khi có.
    markdown: str = ""


# --------------------------------------------------------------------------
# Nạp engine (chịu được nhiều phiên bản RapidOCR)
# --------------------------------------------------------------------------


class EngineError(RuntimeError):
    pass


def make_engine():
    """
    Chọn engine theo biến môi trường SCANDOC_ENGINE:

        rapidocr    (mặc định) detector + recognizer, có toạ độ từng vùng chữ
        lightonocr  VLM end-to-end, trả markdown, KHÔNG có toạ độ

    Engine VLM tự khai `is_vlm = True` để run_page biết đi nhánh khác.
    """
    name = os.environ.get("SCANDOC_ENGINE", "rapidocr").strip().lower()
    if name in ("", "rapidocr"):
        return TextEngine()
    if name == "lightonocr":
        try:
            from engine_lightonocr import LightOnOcrEngine
        except ImportError as exc:
            raise EngineError(f"Không nạp được engine_lightonocr: {exc}") from exc
        return LightOnOcrEngine()
    raise EngineError(
        f"SCANDOC_ENGINE={name!r} không hợp lệ. Chọn: rapidocr | lightonocr"
    )


class TextEngine:
    """Wrapper cho RapidOCR 1.x (rapidocr_onnxruntime) và 2.x/3.x (rapidocr)."""

    def __init__(self) -> None:
        self.impl = None
        self.flavor = ""
        last = None
        for mod, flavor in (("rapidocr", "v2"), ("rapidocr_onnxruntime", "v1")):
            try:
                m = __import__(mod, fromlist=["RapidOCR"])
                self.impl = m.RapidOCR()
                self.flavor = flavor
                break
            except Exception as exc:  # pragma: no cover - phụ thuộc môi trường
                last = exc
        if self.impl is None:
            raise EngineError(
                "Không nạp được RapidOCR.\n"
                "Cài bằng:  pip install rapidocr onnxruntime\n"
                "hoặc:      pip install rapidocr-onnxruntime\n"
                f"Chi tiết: {last}"
            )

    def __call__(
        self,
        img: np.ndarray,
        text_score: float = 0.5,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.6,
        use_cls: bool = True,
    ) -> List[Box]:
        """Gọi engine với thang dự phòng: đầy đủ tham số -> tối thiểu -> trần."""
        attempts = [
            dict(
                use_det=True,
                use_cls=use_cls,
                use_rec=True,
                text_score=text_score,
                box_thresh=box_thresh,
                unclip_ratio=unclip_ratio,
            ),
            dict(use_det=True, use_cls=use_cls, use_rec=True),
            dict(),
        ]
        raw = None
        err: Optional[Exception] = None
        for kw in attempts:
            try:
                raw = self.impl(img, **kw)
                err = None
                break
            except TypeError as exc:
                err = exc
                continue
        if err is not None:
            raise EngineError(f"RapidOCR từ chối tham số: {err}")

        boxes = _normalize_result(raw)
        return [b for b in boxes if b.score >= text_score * 0.6 and b.text.strip()]


def _normalize_result(raw: Any) -> List[Box]:
    """Chuẩn hoá output của mọi phiên bản RapidOCR về List[Box]."""
    out: List[Box] = []
    if raw is None:
        return out

    # v1: engine(img) -> (result, elapse)
    if isinstance(raw, tuple) and len(raw) == 2 and not isinstance(raw[0], str):
        raw = raw[0]
    if raw is None:
        return out

    # v2: đối tượng RapidOCROutput có .boxes / .txts / .scores
    if hasattr(raw, "boxes") and hasattr(raw, "txts"):
        if raw.boxes is None:
            return out
        scores = raw.scores if raw.scores is not None else [1.0] * len(raw.txts)
        for poly, txt, sc in zip(raw.boxes, raw.txts, scores):
            out.append(
                Box(np.asarray(poly, dtype=np.float32).reshape(4, 2), str(txt), float(sc))
            )
        return out

    # v1: list các [poly, text, score]
    try:
        for item in raw:
            poly, txt, sc = item[0], item[1], item[2]
            out.append(
                Box(np.asarray(poly, dtype=np.float32).reshape(4, 2), str(txt), float(sc))
            )
    except Exception:
        pass
    return out


class LatexEngine:
    """Wrapper cho rapid_latex_ocr (ảnh công thức -> chuỗi LaTeX)."""

    def __init__(self) -> None:
        self.impl = None
        try:
            import rapid_latex_ocr as m

            cls = getattr(m, "LatexOCR", None) or getattr(m, "LaTeXOCR", None)
            if cls is None:
                raise ImportError("không tìm thấy lớp LatexOCR")
            self.impl = cls()
        except Exception as exc:
            raise EngineError(
                "Chưa có engine công thức. Cài bằng:  pip install rapid_latex_ocr\n"
                f"Chi tiết: {exc}"
            )

    def __call__(self, crop: np.ndarray) -> str:
        if crop is None or crop.size == 0:
            return ""
        # đệm trắng quanh ảnh giúp mô hình ổn định hơn nhiều
        crop = cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            return ""
        payload: Any = buf.tobytes()
        try:
            res = self.impl(payload)
        except Exception:
            res = self.impl(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        if isinstance(res, tuple):
            res = res[0]
        if hasattr(res, "txt"):
            res = res.txt
        return str(res or "").strip()


# --------------------------------------------------------------------------
# Tiền xử lý
# --------------------------------------------------------------------------


def enhance_document(img: np.ndarray) -> np.ndarray:
    """Làm sạch nhẹ cho tài liệu scan: cân bằng nền, tăng tương phản chữ."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # loại bỏ nền không đều (bóng đèn, giấy ố)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    norm = cv2.divide(gray, bg, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(norm)
    return cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)


def enhance_drawing(img: np.ndarray, upscale: bool = True) -> Tuple[np.ndarray, float]:
    """
    Tăng cường cho bản vẽ kỹ thuật / đồ thị: nét mảnh, chữ nhỏ, nhiều đường kẻ.
    Trả về (ảnh, hệ số phóng to) - nhớ chia toạ độ cho hệ số này.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, 5, 45, 45)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gray = cv2.addWeighted(gray, 1.7, blur, -0.7, 0)

    scale = 1.0
    h, w = gray.shape[:2]
    if upscale and max(h, w) < 2200:
        scale = 2.0 if max(h, w) < 1400 else 1.5
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), scale


def estimate_skew(img: np.ndarray, limit: float = 12.0) -> float:
    """Ước lượng góc nghiêng (độ) của trang văn bản. Trả 0 nếu không chắc."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    thr = cv2.dilate(thr, cv2.getStructuringElement(cv2.MORPH_RECT, (18, 3)), iterations=1)
    pts = cv2.findNonZero(thr)
    if pts is None or len(pts) < 80:
        return 0.0
    angle = cv2.minAreaRect(pts)[-1]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    return float(angle) if abs(angle) <= limit else 0.0


def rotate_keep(img: np.ndarray, angle: float) -> np.ndarray:
    """Xoay quanh tâm, giữ nguyên kích thước (dùng cho khử nghiêng góc nhỏ)."""
    if abs(angle) < 0.15:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


# --------------------------------------------------------------------------
# OCR đa hướng
# --------------------------------------------------------------------------

_ROT_FLAG = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _unrotate_points(pts: np.ndarray, angle: int, w: int, h: int) -> np.ndarray:
    """
    Đưa toạ độ từ ảnh ĐÃ XOAY về ảnh gốc (w, h là kích thước ảnh GỐC).
    Nghịch đảo của cv2.rotate.
    """
    if angle == 0:
        return pts
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    if angle == 90:  # ROTATE_90_CLOCKWISE: (x,y) -> (h-1-y, x)
        return np.stack([y, (h - 1) - x], axis=1)
    if angle == 180:
        return np.stack([(w - 1) - x, (h - 1) - y], axis=1)
    if angle == 270:  # COUNTERCLOCKWISE: (x,y) -> (y, w-1-x)
        return np.stack([(w - 1) - y, x], axis=1)
    return pts


def _iou(a: Box, b: Box) -> float:
    ax0, ay0, ax1, ay1 = a.rect
    bx0, by0, bx1, by1 = b.rect
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(boxes: Sequence[Box], iou_thr: float = 0.35) -> List[Box]:
    """Khử trùng lặp giữa các hướng quét - giữ box có score cao hơn."""
    kept: List[Box] = []
    for b in sorted(boxes, key=lambda z: -z.score):
        if all(_iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return kept


def ocr_multi_angle(
    engine: TextEngine,
    img: np.ndarray,
    angles: Sequence[int] = (0, 90, 270),
    **kw: Any,
) -> List[Box]:
    """Quét ảnh ở nhiều hướng rồi gộp - cần cho bản vẽ có chữ dọc."""
    h, w = img.shape[:2]
    out: List[Box] = []
    for ang in angles:
        src = img if ang == 0 else cv2.rotate(img, _ROT_FLAG[ang])
        for b in engine(src, **kw):
            b.poly = _unrotate_points(b.poly, ang, w, h).astype(np.float32)
            b.angle = ang
            out.append(b)
    return merge_boxes(out)


# --------------------------------------------------------------------------
# Công thức toán
# --------------------------------------------------------------------------

_MATH_CHARS = set("=+−×÷±∓≈≠≤≥∫∑∏√∞∂∇∈∉⊂⊃∪∩αβγδεζηθλμνξπρστφχψωΓΔΘΛΞΠΣΦΨΩ^_∀∃")
_MATH_PAT = re.compile(r"(\\frac|\\sqrt|\\int|\\sum|[a-zA-Z]\s*[=<>]\s*[-\d(])")


def looks_like_formula(box: Box, page_w: int) -> bool:
    """Đoán một dòng có phải công thức hay không (không cần model layout)."""
    t = box.text.strip()
    if len(t) < 2:
        return False
    n_math = sum(1 for c in t if c in _MATH_CHARS)
    n_alpha = sum(1 for c in t if c.isalpha())
    if n_math == 0 and not _MATH_PAT.search(t):
        return False
    ratio = n_math / max(1, len(t))
    x0, _, x1, _ = box.rect
    centered = abs((x0 + x1) / 2 - page_w / 2) < page_w * 0.12 and (x1 - x0) < page_w * 0.85
    return ratio >= 0.12 or (centered and n_alpha <= len(t) * 0.6)


def crop_poly(img: np.ndarray, poly: np.ndarray, pad: int = 6) -> np.ndarray:
    x0, y0 = poly[:, 0].min(), poly[:, 1].min()
    x1, y1 = poly[:, 0].max(), poly[:, 1].max()
    h, w = img.shape[:2]
    x0 = int(max(0, x0 - pad))
    y0 = int(max(0, y0 - pad))
    x1 = int(min(w, x1 + pad))
    y1 = int(min(h, y1 + pad))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((1, 1, 3), np.uint8)
    return img[y0:y1, x0:x1]


def detect_layout_regions(img: np.ndarray) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """Dùng rapid_layout nếu có, trả [(label, (x0,y0,x1,y1))]. Lỗi -> []."""
    try:
        from rapid_layout import RapidLayout  # type: ignore

        try:
            engine = RapidLayout(model_type="pp_layout_cdla")
        except TypeError:
            engine = RapidLayout()
        res = engine(img)
        boxes, scores, labels = (res + (None,) * 4)[:3] if isinstance(res, tuple) else (None, None, None)
        if boxes is None and hasattr(res, "boxes"):
            boxes, labels = res.boxes, res.class_names
        if boxes is None:
            return []
        out = []
        for bb, lb in zip(boxes, labels):
            x0, y0, x1, y1 = [int(v) for v in bb[:4]]
            out.append((str(lb).lower(), (x0, y0, x1, y1)))
        return out
    except Exception:
        return []


# --------------------------------------------------------------------------
# Pipeline chính
# --------------------------------------------------------------------------


def sort_reading_order(boxes: Sequence[Box]) -> List[List[Box]]:
    """Gom box thành từng dòng theo thứ tự đọc trên->dưới, trái->phải."""
    if not boxes:
        return []
    med_h = float(np.median([max(b.h, 1.0) for b in boxes]))
    ordered = sorted(boxes, key=lambda b: b.cy)
    lines: List[List[Box]] = [[ordered[0]]]
    for b in ordered[1:]:
        ref = float(np.mean([z.cy for z in lines[-1]]))
        if abs(b.cy - ref) <= med_h * 0.62:
            lines[-1].append(b)
        else:
            lines.append([b])
    return [sorted(ln, key=lambda b: b.rect[0]) for ln in lines]


def run_page(
    img: np.ndarray,
    engine: TextEngine,
    mode: str = "document",
    latex_engine: Optional[LatexEngine] = None,
    multi_angle: bool = False,
    deskew: bool = True,
    enhance: bool = True,
    text_score: float = 0.5,
) -> PageResult:
    """
    mode: "document" (văn bản) | "math" (tài liệu toán) | "drawing" (bản vẽ/đồ thị)
    Toạ độ trong kết quả luôn khớp với ảnh `img` đầu vào.
    """
    import time

    t0 = time.time()
    h, w = img.shape[:2]

    # Engine VLM đọc cả trang một lần và trả markdown, không có toạ độ nên bỏ
    # qua toàn bộ tiền xử lý / quét đa hướng / gộp box bên dưới.
    if getattr(engine, "is_vlm", False):
        md = engine(img)
        return PageResult(
            boxes=[], width=w, height=h, elapsed=time.time() - t0,
            note=f"engine {getattr(engine, 'flavor', 'vlm')} — không có toạ độ vùng chữ",
            markdown=md,
        )

    work = img
    scale = 1.0
    notes: List[str] = []

    if mode == "drawing":
        if enhance:
            work, scale = enhance_drawing(img)
        boxes = ocr_multi_angle(
            engine,
            work,
            angles=(0, 90, 270) if multi_angle else (0,),
            text_score=max(0.35, text_score - 0.15),
            box_thresh=0.35,
            unclip_ratio=1.9,
        )
    else:
        angle = estimate_skew(img) if deskew else 0.0
        work = rotate_keep(img, -angle) if angle else img
        if enhance:
            work = enhance_document(work)
        if angle:
            notes.append(f"khử nghiêng {angle:+.1f}°")
        boxes = ocr_multi_angle(
            engine,
            work,
            angles=(0, 90, 270) if multi_angle else (0,),
            text_score=text_score,
        )
        if angle:
            # đưa toạ độ về ảnh gốc chưa xoay
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            for b in boxes:
                pts = np.hstack([b.poly, np.ones((4, 1), np.float32)])
                b.poly = (pts @ m.T).astype(np.float32)

    if scale != 1.0:
        for b in boxes:
            b.poly = (b.poly / scale).astype(np.float32)

    # --- công thức ---
    if mode == "math":
        regions = [r for r in detect_layout_regions(img) if "equation" in r[0] or "formula" in r[0]]
        if regions:
            notes.append(f"layout: {len(regions)} vùng công thức")
            for _, (x0, y0, x1, y1) in regions:
                poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                fb = Box(poly, "", 1.0, kind="formula")
                boxes = [b for b in boxes if _iou(b, fb) < 0.45]
                boxes.append(fb)
        else:
            for b in boxes:
                if looks_like_formula(b, w):
                    b.kind = "formula"

        if latex_engine is not None:
            for b in boxes:
                if b.kind == "formula":
                    tex = latex_engine(crop_poly(img, b.poly, pad=8))
                    if tex:
                        b.text = tex
                        b.score = max(b.score, 0.9)
                    else:
                        b.kind = "text"
        elif any(b.kind == "formula" for b in boxes):
            notes.append("chưa cài rapid_latex_ocr - công thức chỉ được đánh dấu")

    return PageResult(
        boxes=boxes, width=w, height=h, elapsed=time.time() - t0, note="; ".join(notes)
    )


# --------------------------------------------------------------------------
# Xuất kết quả
# --------------------------------------------------------------------------


def to_text(page: PageResult) -> str:
    if not page.boxes and page.markdown:
        return page.markdown
    return "\n".join(
        " ".join(b.text for b in line) for line in sort_reading_order(page.boxes)
    )


def to_markdown(page: PageResult, title: str = "") -> str:
    out: List[str] = []
    if title:
        out.append(f"## {title}\n")
    for line in sort_reading_order(page.boxes):
        if len(line) == 1 and line[0].kind == "formula":
            out.append(f"\n$$\n{line[0].text}\n$$\n")
            continue
        parts = [
            f"${b.text}$" if b.kind == "formula" else b.text for b in line
        ]
        out.append(" ".join(parts))
    return "\n".join(out)


def to_latex_only(page: PageResult) -> str:
    tex = [b.text for b in sort_reading_order_flat(page) if b.kind == "formula"]
    return "\n\n".join(f"$$\n{t}\n$$" for t in tex)


def sort_reading_order_flat(page: PageResult) -> List[Box]:
    return [b for line in sort_reading_order(page.boxes) for b in line]


def to_json(page: PageResult) -> str:
    return json.dumps(
        {
            "width": page.width,
            "height": page.height,
            "elapsed": round(page.elapsed, 3),
            "note": page.note,
            "boxes": [b.to_dict() for b in sort_reading_order_flat(page)],
        },
        ensure_ascii=False,
        indent=2,
    )


# --------------------------------------------------------------------------
# Nạp ảnh / PDF
# --------------------------------------------------------------------------

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_pages(path: str, dpi: int = 220) -> List[np.ndarray]:
    """Trả về danh sách ảnh BGR. Hỗ trợ ảnh thường và PDF (cần pymupdf)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        try:
            import fitz  # type: ignore
        except ImportError as exc:
            raise EngineError("Đọc PDF cần:  pip install pymupdf") from exc
        pages = []
        with fitz.open(path) as doc:
            for pg in doc:
                pix = pg.get_pixmap(dpi=dpi)
                arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                elif pix.n == 3:
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                else:
                    arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                pages.append(np.ascontiguousarray(arr))
        return pages

    if ext in IMAGE_EXT:
        buf = np.fromfile(path, dtype=np.uint8)  # chịu được đường dẫn tiếng Việt
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise EngineError(f"Không đọc được ảnh: {path}")
        return [img]

    raise EngineError(f"Định dạng không hỗ trợ: {ext}")
