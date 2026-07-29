"""
exporters.py - Dựng cấu trúc tài liệu từ kết quả OCR rồi xuất ra .md / .html.

OCR chỉ trả về các dòng rời rạc. Muốn file xuất ra đọc được như một tài liệu
thật thì phải đoán lại bố cục: đâu là tiêu đề, đâu là đoạn văn liền mạch, đâu
là gạch đầu dòng, đâu là công thức. Toàn bộ phần đoán đó nằm ở `build_blocks`,
hai hàm xuất bên dưới chỉ việc đổ khuôn.

Module này không phụ thuộc Tk nên dùng lại được cho script dòng lệnh.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import os
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

import cv2
import numpy as np

import ocr_core as core

# ---------------------------------------------------------------------------
# Cấu trúc trung gian
# ---------------------------------------------------------------------------


@dataclass
class Block:
    kind: str                                    # heading | para | list | formula
    text: str = ""
    level: int = 2                               # cho heading
    items: List[str] = field(default_factory=list)  # cho list


@dataclass
class _Line:
    text: str
    x0: float
    x1: float
    height: float
    formula: bool


_LIST_PAT = re.compile(r"^\s*(?:[-–—•·*+]|\(?\d{1,2}[.)]|[a-zA-Z][.)])\s+")
_SENT_END = ".!?:;”\"')】。"


def _lines_of(page: core.PageResult) -> List[_Line]:
    out: List[_Line] = []
    for line in core.sort_reading_order(page.boxes):
        text = " ".join(b.text for b in line).strip()
        if not text:
            continue
        out.append(
            _Line(
                text=text,
                x0=min(b.rect[0] for b in line),
                x1=max(b.rect[2] for b in line),
                height=max(b.h for b in line),
                formula=all(b.kind == "formula" for b in line),
            )
        )
    return out


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_MD_LIST = re.compile(r"^\s*(?:[-*+]|\d{1,2}[.)])\s+(.*)$")


def blocks_from_markdown(md: str) -> List[Block]:
    """
    Markdown -> Block[]. Dùng cho engine VLM: nó trả sẵn markdown đã sắp xếp nên
    không cần đoán lại bố cục, chỉ cần đưa về đúng cấu trúc để hai hàm xuất bên
    dưới chạy y như với RapidOCR.
    """
    blocks: List[Block] = []
    para: List[str] = []
    items: List[str] = []
    in_formula = False
    formula: List[str] = []

    def flush_para():
        if para:
            blocks.append(Block("para", " ".join(para)))
            para.clear()

    def flush_items():
        if items:
            blocks.append(Block("list", items=list(items)))
            items.clear()

    for raw in md.splitlines():
        line = raw.rstrip()

        if line.strip().startswith("$$"):
            if in_formula:
                blocks.append(Block("formula", "\n".join(formula).strip()))
                formula.clear()
                in_formula = False
            else:
                flush_para()
                flush_items()
                in_formula = True
            continue
        if in_formula:
            formula.append(line)
            continue

        if not line.strip():
            flush_para()
            flush_items()
            continue

        m = _MD_HEADING.match(line)
        if m:
            flush_para()
            flush_items()
            level = 1 if len(m.group(1)) == 1 else 2
            blocks.append(Block("heading", m.group(2).strip(), level=level))
            continue

        m = _MD_LIST.match(line)
        if m:
            flush_para()
            items.append(m.group(1).strip())
            continue

        flush_items()
        para.append(line.strip())

    if in_formula and formula:
        blocks.append(Block("formula", "\n".join(formula).strip()))
    flush_para()
    flush_items()
    return blocks


def build_blocks(page: core.PageResult) -> List[Block]:
    """Gom các dòng OCR thành khối tài liệu (tiêu đề / đoạn / danh sách / công thức)."""
    # Engine VLM không có toạ độ nhưng đã trả markdown sẵn — dùng thẳng.
    if not page.boxes and page.markdown:
        return blocks_from_markdown(page.markdown)

    lines = _lines_of(page)
    if not lines:
        return []

    heights = sorted(l.height for l in lines)
    med_h = heights[len(heights) // 2] or 1.0
    page_w = float(page.width or max(l.x1 for l in lines) or 1.0)

    blocks: List[Block] = []
    para: List[str] = []
    items: List[str] = []

    def flush_para() -> None:
        if para:
            blocks.append(Block("para", " ".join(para)))
            para.clear()

    def flush_items() -> None:
        if items:
            blocks.append(Block("list", items=list(items)))
            items.clear()

    for ln in lines:
        if ln.formula:
            flush_para()
            flush_items()
            blocks.append(Block("formula", ln.text))
            continue

        # Tiêu đề: chữ to hơn hẳn phần còn lại, hoặc dòng ngắn viết hoa toàn bộ.
        big = ln.height >= med_h * 1.30 and len(ln.text) <= 120
        shouty = ln.text.isupper() and 3 <= len(ln.text) <= 90
        if big or shouty:
            flush_para()
            flush_items()
            level = 1 if ln.height >= med_h * 1.75 else 2
            blocks.append(Block("heading", ln.text, level=level))
            continue

        if _LIST_PAT.match(ln.text):
            flush_para()
            items.append(_LIST_PAT.sub("", ln.text, count=1).strip())
            continue

        flush_items()
        if para and para[-1].endswith("-"):
            para[-1] = para[-1][:-1] + ln.text  # nối chữ bị ngắt ngang dòng
        else:
            para.append(ln.text)

        # Dòng kết thúc sớm so với mép phải => hết đoạn.
        short_tail = ln.x1 < page_w * 0.72
        ends_sentence = ln.text[-1:] in _SENT_END and ln.x1 < page_w * 0.9
        if short_tail or ends_sentence:
            flush_para()

    flush_para()
    flush_items()
    return blocks


# ---------------------------------------------------------------------------
# Ảnh trang — cần cho bản vẽ / đồ thị, nơi hình mới là nội dung chính
# ---------------------------------------------------------------------------

OVERLAY_BGR = (181, 189, 61)  # #3dbdb5 ở hệ BGR


def render_overlay(img_bgr: np.ndarray, boxes: Sequence[core.Box]) -> np.ndarray:
    """
    Vẽ khung + số thứ tự của từng vùng chữ lên ảnh, đánh số theo đúng thứ tự đọc
    để đối chiếu được với bảng kết quả bên dưới khi in ra.
    """
    out = img_bgr.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    for i, b in enumerate(boxes, 1):
        poly = b.poly.astype(np.int32)
        cv2.polylines(out, [poly], True, OVERLAY_BGR, 1, cv2.LINE_AA)
        x = int(poly[:, 0].min())
        y = int(poly[:, 1].min())
        label = str(i)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        bx = max(0, x - 1)
        by = max(th + 5, y - 1)
        cv2.rectangle(out, (bx, by - th - 5), (bx + tw + 6, by), OVERLAY_BGR, -1)
        cv2.putText(out, label, (bx + 3, by - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def encode_image(img_bgr: np.ndarray, max_w: int = 1800) -> str:
    """
    ndarray -> data URI nhúng thẳng vào HTML (file xuất ra vẫn tự chứa, không
    kèm thư mục ảnh rời). Thử cả PNG lẫn JPEG rồi giữ bản nhẹ hơn: nét vẽ kỹ
    thuật nén PNG nhỏ hơn nhiều, còn ảnh chụp thì ngược lại.
    """
    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, max(1, round(h * max_w / w))),
                             interpolation=cv2.INTER_AREA)
    ok_p, png = cv2.imencode(".png", img_bgr)
    ok_j, jpg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok_p and (not ok_j or png.size <= jpg.size):
        return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


def save_page_images(
    results: Sequence[Optional[core.PageResult]],
    images: Sequence[Optional[np.ndarray]],
    out_dir: str,
    stem: str,
    annotate: bool = True,
) -> List[str]:
    """Ghi ảnh từng trang ra PNG cạnh file .md, trả về danh sách tên file."""
    names: List[str] = []
    for i, (res, img) in enumerate(zip(results, images), 1):
        if res is None or img is None:
            continue
        pic = render_overlay(img, core.sort_reading_order_flat(res)) if annotate else img
        path = unique_path(out_dir, f"{stem}-trang{i}", ".png")
        cv2.imwrite(path, pic)
        names.append(os.path.basename(path))
    return names


def _page_image_uri(
    res: Optional[core.PageResult],
    img: Optional[np.ndarray],
    annotate: bool,
) -> Optional[str]:
    if img is None:
        return None
    pic = img
    if annotate and res is not None:
        pic = render_overlay(img, core.sort_reading_order_flat(res))
    return encode_image(pic)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def blocks_to_markdown(blocks: Sequence[Block], offset: int = 0) -> str:
    """offset: đẩy cấp tiêu đề xuống, để không đụng cấp của tiêu đề bao ngoài."""
    out: List[str] = []
    for b in blocks:
        if b.kind == "heading":
            out.append(f"{'#' * min(6, b.level + 1 + offset)} {b.text}\n")
        elif b.kind == "formula":
            out.append(f"$$\n{b.text}\n$$\n")
        elif b.kind == "list":
            out.extend(f"- {it}" for it in b.items)
            out.append("")
        else:
            out.append(f"{b.text}\n")
    return "\n".join(out).strip() + "\n"


def page_to_markdown(page: core.PageResult, title: str = "") -> str:
    md = blocks_to_markdown(build_blocks(page), offset=1 if title else 0)
    return f"## {title}\n\n{md}" if title else md


def boxes_to_markdown_table(page: core.PageResult) -> str:
    """Bảng đánh số từng vùng chữ — dùng cho bản vẽ, nơi text rời rạc chứ không thành câu."""
    rows = ["| # | Nội dung đọc được | Tin cậy | Góc |", "| ---: | :--- | ---: | ---: |"]
    for i, b in enumerate(core.sort_reading_order_flat(page), 1):
        text = b.text.replace("|", "\\|")
        rows.append(f"| {i} | {text} | {b.score:.2f} | {b.angle}° |")
    return "\n".join(rows) + "\n"


def document_to_markdown(
    pages: Sequence[Optional[core.PageResult]],
    meta: dict,
    image_names: Optional[Sequence[str]] = None,
    table: bool = False,
) -> str:
    """
    Ghép nhiều trang thành một file .md.

    image_names: tên file ảnh đã ghi cạnh file .md (xem `save_page_images`) — cần
    cho bản vẽ, vì bản thân hình mới là nội dung, chữ chỉ là kích thước rời rạc.
    table: xuất bảng đánh số thay cho đoạn văn.
    """
    multi = _count_scanned(pages) > 1
    parts: List[str] = [f"# {meta.get('title', 'Kết quả OCR')}", f"> {_meta_line(meta)}"]
    pic = list(image_names or [])
    n = 0
    for i, page in enumerate(pages, 1):
        if page is None:
            continue
        if multi:
            parts.append(f"---\n\n## Trang {i}")
        if n < len(pic):
            parts.append(f"![Trang {i}]({pic[n]})")
            n += 1
        parts.append(
            boxes_to_markdown_table(page) if table
            else blocks_to_markdown(build_blocks(page), offset=1 if multi else 0)
        )
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(parts)).strip() + "\n"


# ---------------------------------------------------------------------------
# HTML khổ A4 (in / xuất PDF)
# ---------------------------------------------------------------------------

_A4_CSS = """
@page {
  size: A4 %(orientation)s;
  margin: 18mm 16mm 20mm 16mm;
  @bottom-right { content: counter(page) " / " counter(pages); font-size: 9pt; color: #64748b; }
  @bottom-left  { content: "%(footer)s"; font-size: 8pt; color: #94a3b8; font-style: italic; }
}

*, *::before, *::after { box-sizing: border-box; }

body {
  margin: 0;
  padding: 0 0 3rem;
  background: #e8e2d8;
  color: #1e293b;
  font-family: "Instrument Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
  font-size: 10.5pt;
  line-height: 1.62;
}

/* thanh công cụ — chỉ hiện trên màn hình */
.toolbar {
  position: sticky; top: 0; z-index: 9;
  display: flex; gap: .6rem; align-items: center; flex-wrap: wrap;
  padding: .7rem 1rem;
  background: #12161d; color: #e8ecf1;
  box-shadow: 0 8px 24px -12px rgba(18, 21, 26, .4);
}
.toolbar .name { font-weight: 600; margin-right: auto; font-size: .95rem; }
.toolbar .hint { color: #93a0b0; font-size: .8rem; }
.btn {
  border: 1px solid #3dbdb5; border-radius: 8px;
  background: #3dbdb5; color: #061413;
  padding: .42rem .9rem; font: inherit; font-size: .85rem; font-weight: 600;
  cursor: pointer;
}
.btn:hover { background: #5dcec7; border-color: #5dcec7; }

/* tờ A4 mô phỏng trên màn hình */
.sheet {
  width: %(sheet_w)s; min-height: %(sheet_h)s;
  margin: 1.5rem auto; padding: 18mm 16mm 20mm;
  background: #ffffff;
  box-shadow: 0 20px 50px -24px rgba(18, 21, 26, .45);
}

/* ảnh trang — bản vẽ / đồ thị thì đây mới là nội dung chính */
figure.page-img {
  margin: 0 0 1rem; text-align: center;
  page-break-inside: avoid; break-inside: avoid;
}
figure.page-img img {
  max-width: 100%%; height: auto;
  border: 1px solid #cbd5e1; border-radius: 4px;
}
figure.page-img figcaption {
  margin-top: .35rem; font-size: 8.5pt; color: #64748b;
}

table.ocr {
  width: 100%%; border-collapse: collapse; font-size: 9.5pt; margin-bottom: 1rem;
}
table.ocr th {
  background: #0d6e6e; color: #fff; text-align: left;
  padding: 5px 8px; border: 1px solid #cbd5e1;
}
table.ocr td { padding: 4px 8px; border: 1px solid #cbd5e1; vertical-align: top; }
table.ocr tr:nth-child(even) td { background: #f8fafc; }
table.ocr td.n { text-align: right; width: 2.6rem; color: #0d6e6e; font-weight: 600; }
table.ocr td.sc, table.ocr td.ang { text-align: right; width: 4rem; color: #64748b; }

.doc-title {
  font-family: "Space Grotesk", "Segoe UI Semibold", "Segoe UI", sans-serif;
  font-size: 19pt; font-weight: 700; line-height: 1.25;
  margin: 0 0 .35rem; color: #0f172a;
}
.doc-meta {
  font-size: 9pt; color: #64748b;
  padding-bottom: .7rem; margin-bottom: 1.4rem;
  border-bottom: 2px solid #0d6e6e;
}
.doc-meta span + span::before { content: " · "; color: #cbd5e1; }

h1.b, h2.b {
  font-family: "Space Grotesk", "Segoe UI Semibold", "Segoe UI", sans-serif;
  color: #0f2e2e; page-break-after: avoid; break-after: avoid;
}
h1.b { font-size: 15pt; margin: 1.5rem 0 .55rem; border-left: 4px solid #0d6e6e; padding-left: .6rem; }
h2.b { font-size: 12.5pt; margin: 1.15rem 0 .4rem; color: #0d6e6e; }
p.b  { margin: 0 0 .62rem; text-align: justify; hyphens: auto; }
ul.b { margin: 0 0 .7rem; padding-left: 1.2rem; }
ul.b li { margin-bottom: .18rem; }

.formula {
  margin: .8rem 0; padding: .6rem .8rem;
  background: #f6faf9; border-left: 3px solid #0d6e6e; border-radius: 0 6px 6px 0;
  font-family: "IBM Plex Mono", Consolas, monospace; font-size: 9.5pt;
  overflow-x: auto; page-break-inside: avoid; break-inside: avoid;
}

.page-sep {
  margin: 1.6rem 0 1.1rem; border: 0; border-top: 1px dashed #cbd5e1;
}
.page-tag {
  font-size: 8.5pt; letter-spacing: .08em; text-transform: uppercase;
  color: #94a3b8; margin: 0 0 .6rem;
}
.page-break { page-break-before: always; break-before: page; }

.empty { color: #94a3b8; font-style: italic; }

@media print {
  body { background: #fff; padding: 0; }
  .toolbar { display: none !important; }
  .sheet { width: auto; min-height: 0; margin: 0; padding: 0; box-shadow: none; }
}
"""

_A4_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(title)s</title>
<style>%(css)s</style>
</head>
<body>
<div class="toolbar">
  <span class="name">%(title)s</span>
  <span class="hint">Ctrl/Cmd + P → chọn "Lưu dưới dạng PDF", khổ A4</span>
  <button class="btn" onclick="window.print()">In / Lưu PDF</button>
</div>

<article class="sheet">
  <h1 class="doc-title">%(title)s</h1>
  <div class="doc-meta">%(meta)s</div>
%(body)s
</article>
%(mathjax)s
</body>
</html>
"""

_MATHJAX = """
<script>window.MathJax={tex:{inlineMath:[["$","$"]],displayMath:[["$$","$$"]]}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
"""


def _esc(s: str) -> str:
    return html.escape(s, quote=False)


def blocks_to_html(blocks: Sequence[Block]) -> str:
    out: List[str] = []
    for b in blocks:
        if b.kind == "heading":
            tag = "h1" if b.level == 1 else "h2"
            out.append(f'  <{tag} class="b">{_esc(b.text)}</{tag}>')
        elif b.kind == "formula":
            out.append(f'  <div class="formula">$$ {_esc(b.text)} $$</div>')
        elif b.kind == "list":
            lis = "".join(f"<li>{_esc(it)}</li>" for it in b.items)
            out.append(f'  <ul class="b">{lis}</ul>')
        else:
            out.append(f'  <p class="b">{_esc(b.text)}</p>')
    return "\n".join(out)


def boxes_to_html_table(page: core.PageResult) -> str:
    rows = [
        '  <table class="ocr">',
        "    <thead><tr><th>#</th><th>Nội dung đọc được</th>"
        "<th>Tin cậy</th><th>Góc</th></tr></thead>",
        "    <tbody>",
    ]
    for i, b in enumerate(core.sort_reading_order_flat(page), 1):
        rows.append(
            f'      <tr><td class="n">{i}</td><td>{_esc(b.text)}</td>'
            f'<td class="sc">{b.score:.2f}</td><td class="ang">{b.angle}°</td></tr>'
        )
    rows += ["    </tbody>", "  </table>"]
    return "\n".join(rows)


def document_to_html(
    pages: Sequence[Optional[core.PageResult]],
    meta: dict,
    images: Optional[Sequence[Optional[np.ndarray]]] = None,
    table: bool = False,
    annotate: bool = True,
    landscape: Optional[bool] = None,
) -> str:
    """
    Xuất HTML khổ A4: xem trước đúng tỉ lệ trang, in ra là ra PDF luôn.

    images    ảnh gốc từng trang. Có ảnh thì nhúng thẳng vào tài liệu — bắt buộc
              với bản vẽ / đồ thị, vì hình mới là nội dung chứ không phải chữ.
    table     xuất bảng đánh số thay cho đoạn văn (hợp với kích thước rời rạc).
    annotate  vẽ khung + số thứ tự lên ảnh để đối chiếu với bảng.
    landscape None = tự chọn theo ảnh đầu tiên (ảnh ngang -> trang ngang).
    """
    title = meta.get("title") or "Kết quả OCR"
    imgs: List[Optional[np.ndarray]] = list(images or [])
    imgs += [None] * (len(pages) - len(imgs))

    if landscape is None:
        first = next((im for im in imgs if im is not None), None)
        landscape = bool(first is not None and first.shape[1] > first.shape[0])

    body: List[str] = []
    has_formula = False
    multi = _count_scanned(pages) > 1

    for i, (page, img) in enumerate(zip(pages, imgs), 1):
        if page is None:
            continue
        if multi and body:
            body.append('  <div class="page-break"></div>')
        if multi:
            body.append(f'  <p class="page-tag">Trang {i}</p>')

        uri = _page_image_uri(page, img, annotate)
        if uri:
            cap = (f"Trang {i} — {len(page.boxes)} vùng chữ, đánh số theo thứ tự đọc"
                   if annotate else f"Trang {i}")
            body.append(
                f'  <figure class="page-img"><img src="{uri}" alt="Trang {i}">'
                f"<figcaption>{_esc(cap)}</figcaption></figure>"
            )

        if table:
            body.append(boxes_to_html_table(page))
        else:
            blocks = build_blocks(page)
            has_formula = has_formula or any(b.kind == "formula" for b in blocks)
            body.append(blocks_to_html(blocks) if blocks
                        else '  <p class="empty">(trang này không nhận được chữ nào)</p>')

    meta_html = " ".join(f"<span>{_esc(x)}</span>" for x in _meta_parts(meta))
    css = _A4_CSS % {
        "footer": meta.get("footer", "ScanDoc · OCR"),
        "orientation": "landscape" if landscape else "portrait",
        "sheet_w": "297mm" if landscape else "210mm",
        "sheet_h": "210mm" if landscape else "297mm",
    }
    return _A4_HTML % {
        "title": _esc(title),
        "css": css,
        "meta": meta_html,
        "body": "\n".join(body) or '  <p class="empty">(chưa có kết quả)</p>',
        "mathjax": _MATHJAX if has_formula else "",
    }


# ---------------------------------------------------------------------------
# Tiện ích chung
# ---------------------------------------------------------------------------


def _count_scanned(pages: Sequence[Optional[core.PageResult]]) -> int:
    return sum(1 for p in pages if p is not None)


def _meta_parts(meta: dict) -> List[str]:
    parts = []
    if meta.get("source"):
        parts.append(f"Nguồn: {meta['source']}")
    if meta.get("pages"):
        parts.append(f"{meta['pages']} trang")
    if meta.get("mode"):
        parts.append(f"Chế độ: {meta['mode']}")
    parts.append(_dt.datetime.now().strftime("%d/%m/%Y %H:%M"))
    return parts


def _meta_line(meta: dict) -> str:
    return " · ".join(_meta_parts(meta))


def default_output_dir() -> str:
    """
    Thư mục xuất mặc định: `untrack/output` ở gốc repo nếu tìm thấy (đã được
    .gitignore nên file kết quả không lọt vào commit), nếu không thì `./output`
    ngay cạnh app.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    d = here
    while True:
        cand = os.path.join(d, "untrack", "output")
        if os.path.isdir(cand):
            return cand
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    out = os.path.join(here, "output")
    os.makedirs(out, exist_ok=True)
    return out


_SAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def unique_path(folder: str, stem: str, ext: str) -> str:
    """Đường dẫn chưa tồn tại — không bao giờ ghi đè kết quả cũ."""
    os.makedirs(folder, exist_ok=True)
    stem = _SAFE.sub("-", stem).strip() or "ket-qua"
    path = os.path.join(folder, stem + ext)
    n = 2
    while os.path.exists(path):
        path = os.path.join(folder, f"{stem}-{n}{ext}")
        n += 1
    return path


def write_text(path: str, text: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path
