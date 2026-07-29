"""
cli.py - ScanDoc bản dòng lệnh, không cần giao diện.

Dùng đúng `ocr_core` và `exporters` như app desktop (hai module này không import
Tk), nên kết quả ra giống hệt bản GUI — chỉ khác là chạy được trong container,
trên server, hoặc trong cron.

    python cli.py anh.png
    python cli.py thu-muc/ --mode drawing --multi-angle -f md html
    python cli.py *.pdf --merge -o ket-qua/

Trong Docker:
    docker compose run --rm scandoc /data/in --mode document
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

import cv2  # noqa: F401  (ocr_core cần, import sớm để lỗi hiện ra rõ ràng)

import exporters as ex
import ocr_core as core

MODES = ("document", "math", "drawing")
FORMATS = ("md", "html", "txt", "json")

DOC_EXT = core.IMAGE_EXT | {".pdf"}


def log(msg: str, quiet: bool = False) -> None:
    """Log ra stderr để stdout còn dùng cho pipe được."""
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def collect_inputs(paths: List[str]) -> List[str]:
    """Mở rộng thư mục thành danh sách file ảnh/PDF, giữ thứ tự đã sắp xếp."""
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            out.extend(
                os.path.join(p, f)
                for f in sorted(os.listdir(p))
                if os.path.splitext(f)[1].lower() in DOC_EXT
            )
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise SystemExit(f"Không tìm thấy: {p}")
    if not out:
        raise SystemExit("Không có file ảnh hoặc PDF nào để xử lý.")
    return out


def write_outputs(
    results: List[Optional[core.PageResult]],
    meta: dict,
    out_dir: str,
    formats: List[str],
    stem: str,
    quiet: bool = False,
    images: Optional[List] = None,
    table: bool = False,
) -> List[str]:
    written: List[str] = []
    if "md" in formats:
        names = (ex.save_page_images(results, images, out_dir, stem)
                 if images else [])
        written.extend(os.path.join(out_dir, n) for n in names)
        written.append(ex.write_text(
            ex.unique_path(out_dir, stem, ".md"),
            ex.document_to_markdown(results, meta, image_names=names, table=table),
        ))
    if "html" in formats:
        written.append(ex.write_text(
            ex.unique_path(out_dir, stem + "-a4", ".html"),
            ex.document_to_html(results, meta, images=images, table=table),
        ))
    if "txt" in formats:
        body = "\n\n".join(core.to_text(r) for r in results if r is not None)
        written.append(ex.write_text(ex.unique_path(out_dir, stem, ".txt"), body))
    if "json" in formats:
        import json

        payload = {
            "source": meta.get("source", ""),
            "mode": meta.get("mode", ""),
            "pages": [
                {
                    "index": i,
                    "width": r.width,
                    "height": r.height,
                    "elapsed": round(r.elapsed, 3),
                    "note": r.note,
                    "boxes": [b.to_dict() for b in core.sort_reading_order_flat(r)],
                }
                for i, r in enumerate(results, 1)
                if r is not None
            ],
        }
        written.append(ex.write_text(
            ex.unique_path(out_dir, stem, ".json"),
            json.dumps(payload, ensure_ascii=False, indent=2),
        ))
    for p in written:
        log(f"    → {p}", quiet)
    return written


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scandoc",
        description="OCR tài liệu (ảnh / PDF) rồi xuất ra Markdown, HTML khổ A4, text hoặc JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Trong Docker:")[0].split("    python")[0].strip(),
    )
    ap.add_argument("inputs", nargs="+", metavar="ĐƯỜNG-DẪN",
                    help="file ảnh/PDF, hoặc thư mục chứa chúng")
    ap.add_argument("-o", "--out", metavar="THƯ-MỤC",
                    help="thư mục ghi kết quả (mặc định: untrack/output hoặc ./output)")
    ap.add_argument("-m", "--mode", choices=MODES, default="document",
                    help="document = văn bản (mặc định), math = tài liệu toán, drawing = bản vẽ/đồ thị")
    ap.add_argument("-f", "--format", nargs="+", choices=FORMATS, default=["md", "html"],
                    metavar="ĐỊNH-DẠNG", dest="formats",
                    help=f"một hoặc nhiều: {' '.join(FORMATS)} (mặc định: md html)")
    ap.add_argument("--merge", action="store_true",
                    help="gộp mọi file đầu vào thành MỘT tài liệu thay vì mỗi file một bộ kết quả")
    ap.add_argument("--multi-angle", action="store_true",
                    help="quét thêm hướng 90°/270° — cần cho bản vẽ có chữ dọc, chậm khoảng 3×")
    img = ap.add_mutually_exclusive_group()
    img.add_argument("--with-image", dest="with_image", action="store_true", default=None,
                     help="nhúng ảnh trang (có đánh số vùng chữ) vào file xuất ra "
                          "— mặc định BẬT với --mode drawing")
    img.add_argument("--no-image", dest="with_image", action="store_false",
                     help="chỉ xuất chữ, không kèm ảnh")
    ap.add_argument("--table", dest="table", action="store_true", default=None,
                    help="xuất bảng đánh số thay cho đoạn văn "
                         "— mặc định BẬT với --mode drawing")
    ap.add_argument("--no-enhance", action="store_true", help="tắt tăng cường ảnh")
    ap.add_argument("--no-deskew", action="store_true", help="tắt tự khử nghiêng")
    ap.add_argument("--score", type=float, default=0.5, metavar="0.2-0.9",
                    help="ngưỡng tin cậy (mặc định 0.5; hạ xuống 0.3 nếu chữ mờ)")
    ap.add_argument("--dpi", type=int, default=220, help="DPI khi render trang PDF (mặc định 220)")
    ap.add_argument("-q", "--quiet", action="store_true", help="không in tiến trình")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    # Bản vẽ: hình mới là nội dung, chữ chỉ là kích thước rời rạc -> mặc định
    # kèm ảnh và xuất dạng bảng thay vì gộp thành đoạn văn.
    is_drawing = args.mode == "drawing"
    with_image = is_drawing if args.with_image is None else args.with_image
    as_table = is_drawing if args.table is None else args.table

    files = collect_inputs(args.inputs)
    out_dir = args.out or ex.default_output_dir()
    os.makedirs(out_dir, exist_ok=True)

    log(f"ScanDoc · {len(files)} tệp · chế độ {args.mode} · ghi vào {out_dir}", args.quiet)

    try:
        engine = core.make_engine()  # đổi bằng biến môi trường SCANDOC_ENGINE
    except core.EngineError as exc:
        print(exc, file=sys.stderr)
        return 2
    log(f"Engine sẵn sàng ({engine.flavor}).", args.quiet)

    latex = None
    if args.mode == "math":
        try:
            latex = core.LatexEngine()
        except core.EngineError as exc:
            log(f"CẢNH BÁO: {str(exc).splitlines()[0]}", args.quiet)
            log("         Công thức sẽ chỉ được đánh dấu, không dịch sang LaTeX.", args.quiet)

    run_kw = dict(
        mode=args.mode,
        latex_engine=latex,
        multi_angle=args.multi_angle,
        deskew=not args.no_deskew,
        enhance=not args.no_enhance,
        text_score=args.score,
    )

    all_results: List[Optional[core.PageResult]] = []
    all_pages: List = []
    t0 = time.time()
    n_box = 0

    for path in files:
        try:
            pages = core.load_pages(path, dpi=args.dpi)
        except core.EngineError as exc:
            log(f"BỎ QUA {os.path.basename(path)}: {exc}", args.quiet)
            continue

        log(f"  {os.path.basename(path)} — {len(pages)} trang", args.quiet)
        results: List[Optional[core.PageResult]] = []
        for i, page in enumerate(pages, 1):
            res = core.run_page(page, engine, **run_kw)
            n_box += len(res.boxes)
            note = f" · {res.note}" if res.note else ""
            log(f"    trang {i}/{len(pages)}: {len(res.boxes)} vùng chữ · "
                f"{res.elapsed:.2f}s{note}", args.quiet)
            results.append(res)

        if args.merge:
            all_results.extend(results)
            all_pages.extend(pages)
        else:
            stem = os.path.splitext(os.path.basename(path))[0]
            write_outputs(
                results,
                {"title": stem, "source": os.path.basename(path),
                 "pages": len(results), "mode": args.mode,
                 "footer": "ScanDoc · OCR offline"},
                out_dir, args.formats, stem, args.quiet,
                images=pages if with_image else None, table=as_table,
            )

    if args.merge and all_results:
        stem = os.path.splitext(os.path.basename(files[0]))[0] + "-gop"
        write_outputs(
            all_results,
            {"title": stem, "source": f"{len(files)} tệp",
             "pages": len(all_results), "mode": args.mode,
             "footer": "ScanDoc · OCR offline"},
            out_dir, args.formats, stem, args.quiet,
            images=all_pages if with_image else None, table=as_table,
        )

    log(f"Xong: {n_box} vùng chữ · {time.time() - t0:.1f}s", args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
