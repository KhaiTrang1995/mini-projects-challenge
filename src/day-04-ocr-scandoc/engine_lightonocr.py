"""
engine_lightonocr.py - Adapter cho LightOnOCR-2-1B (lightonai) để thử thay RapidOCR.

KHÁC BIỆT QUAN TRỌNG so với RapidOCR
-----------------------------------
RapidOCR là detector + recognizer: trả về từng vùng chữ kèm polygon 4 điểm.
LightOnOCR-2-1B là VLM end-to-end: đưa cả trang vào, nhả ra markdown, **không
có toạ độ**. Vì vậy khi bật engine này thì mất:

  - hiệu ứng quét lộ dần từng vùng chữ (không có box để lộ)
  - chế độ bản vẽ đánh số vùng chữ lên ảnh + bảng đối chiếu
  - build_blocks() đoán tiêu đề/đoạn theo chiều cao box

Bù lại, VLM tự trả markdown đã sắp xếp sẵn nên không cần dựng lại bố cục —
`ocr_core.PageResult.markdown` mang thẳng chuỗi đó và exporters dùng luôn.

Nhà LightOn có bản `lightonai/LightOnOCR-2-1B-bbox` được ghi là có kèm bounding
box. Nếu bản đó trả về toạ độ theo từng vùng chữ thì mới map ngược về Box được
— mình CHƯA kiểm chứng định dạng output của nó, ai thử được thì báo lại.

CÀI ĐẶT (nặng: torch + transformers ~2-3GB, nên để venv riêng)
    python -m pip install "transformers>=5.0.0" torch pillow pypdfium2

DÙNG THỬ ĐỘC LẬP, không cần động vào app
    python engine_lightonocr.py duong-dan-anh.png

BẬT TRONG APP / CLI
    set SCANDOC_ENGINE=lightonocr        (Windows)
    export SCANDOC_ENGINE=lightonocr     (Linux/macOS)

Lưu ý tốc độ: model card ghi 5.71 trang/giây trên một H100. Trên CPU thì chậm
hơn rất nhiều bậc — đừng bất ngờ nếu một trang mất vài phút.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Optional

import numpy as np

MODEL_ID = os.environ.get("SCANDOC_LIGHTONOCR_MODEL", "lightonai/LightOnOCR-2-1B")

# Model card khuyến nghị render trang ở 200 DPI, cạnh dài nhất 1540px.
# Trên CPU nên hạ xuống ~1024: chi phí prefill tăng theo bình phương cạnh ảnh,
# đây là nút vặn ăn tiền nhất.
MAX_SIDE = int(os.environ.get("SCANDOC_LIGHTONOCR_MAX_SIDE", "1540"))
MAX_NEW_TOKENS = int(os.environ.get("SCANDOC_LIGHTONOCR_MAX_TOKENS", "1024"))
# float32 an toàn nhất; bfloat16 giảm nửa RAM và thường nhanh hơn trên CPU mới.
DTYPE_NAME = os.environ.get("SCANDOC_LIGHTONOCR_DTYPE", "").strip().lower()
THREADS = os.environ.get("SCANDOC_LIGHTONOCR_THREADS", "").strip()


class EngineError(RuntimeError):
    pass


def _to_pil(img_bgr: np.ndarray, max_side: int = MAX_SIDE):
    from PIL import Image

    if img_bgr.ndim == 2:
        rgb = np.stack([img_bgr] * 3, axis=-1)
    else:
        rgb = img_bgr[:, :, ::-1]
    pil = Image.fromarray(np.ascontiguousarray(rgb))

    w, h = pil.size
    longest = max(w, h)
    if longest > max_side:
        s = max_side / longest
        pil = pil.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return pil


class LightOnOcrEngine:
    """Trang ảnh -> markdown. Không trả toạ độ, xem phần đầu file."""

    is_vlm = True
    flavor = "lightonocr"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: Optional[str] = None,
        max_side: int = MAX_SIDE,
    ):
        self.max_side = max_side
        try:
            import torch
            from transformers import (
                LightOnOcrForConditionalGeneration,
                LightOnOcrProcessor,
            )
        except ImportError as exc:
            raise EngineError(
                "Thiếu thư viện cho LightOnOCR. Cài bằng:\n"
                '  python -m pip install "transformers>=5.0.0" torch pillow pypdfium2\n'
                f"Chi tiết: {exc}"
            ) from exc

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if THREADS:
            torch.set_num_threads(int(THREADS))

        if DTYPE_NAME:
            self.dtype = getattr(torch, DTYPE_NAME)
        else:
            # bfloat16 trên GPU, float32 trên CPU cho khỏi lỗi kernel
            self.dtype = torch.bfloat16 if device != "cpu" else torch.float32

        t0 = time.time()
        self.model = LightOnOcrForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=self.dtype, low_cpu_mem_usage=True
        ).to(device)
        self.processor = LightOnOcrProcessor.from_pretrained(model_id)
        self.model_id = model_id
        self.load_seconds = time.time() - t0
        self.n_params = sum(p.numel() for p in self.model.parameters())

    # ------------------------------------------------------------------
    # Model card ghi ví dụ truyền ảnh bằng {"type": "image", "url": ...}.
    # Với ảnh có sẵn trong RAM thì key đúng tuỳ phiên bản processor, nên thử
    # lần lượt vài dạng thay vì đoán cứng một dạng — cùng kiểu thang dự phòng
    # mà TextEngine đang dùng cho RapidOCR.
    # ------------------------------------------------------------------
    def _build_inputs(self, pil) -> Any:
        import tempfile

        attempts = [
            [{"role": "user", "content": [{"type": "image", "image": pil}]}],
            [{"role": "user", "content": [{"type": "image", "url": pil}]}],
        ]
        last: Optional[Exception] = None
        for conv in attempts:
            try:
                return self.processor.apply_chat_template(
                    conv, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt",
                )
            except Exception as exc:
                last = exc

        # Dự phòng cuối: ghi ra file tạm rồi truyền đường dẫn
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp = f.name
        pil.save(tmp)
        try:
            conv = [{"role": "user", "content": [{"type": "image", "url": tmp}]}]
            return self.processor.apply_chat_template(
                conv, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
        except Exception as exc:
            raise EngineError(
                "Không dựng được input cho processor — API của LightOnOcrProcessor "
                f"có thể đã đổi.\nLỗi cuối: {exc}\nLỗi trước đó: {last}"
            ) from exc
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def __call__(
        self,
        img_bgr: np.ndarray,
        max_new_tokens: int = MAX_NEW_TOKENS,
        stream: bool = False,
    ) -> str:
        pil = _to_pil(img_bgr, self.max_side)
        inputs = self._build_inputs(pil)
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v)
                  for k, v in dict(inputs).items()}

        gen_kw = {}
        if stream:
            # In token ngay khi model sinh ra. Trên CPU đây là cách nhanh nhất
            # để phân biệt "đang chạy chậm" với "đứng hẳn".
            from transformers import TextStreamer

            gen_kw["streamer"] = TextStreamer(
                self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True
            )

        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kw)

        # cắt bỏ phần prompt, chỉ giữ token model sinh ra
        n_in = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        gen = out[:, n_in:] if n_in else out
        text = self.processor.batch_decode(gen, skip_special_tokens=True)[0]
        return text.strip()


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="engine_lightonocr",
        description="Chạy thử LightOnOCR-2-1B trên một ảnh, có in tiến trình.",
    )
    ap.add_argument("image", help="đường dẫn ảnh")
    ap.add_argument("-t", "--tokens", type=int, default=MAX_NEW_TOKENS,
                    help=f"số token tối đa (mặc định {MAX_NEW_TOKENS}). "
                         "Trên CPU nên thử 32 trước để đo tốc độ.")
    ap.add_argument("-s", "--max-side", type=int, default=MAX_SIDE,
                    help=f"cạnh dài nhất của ảnh (mặc định {MAX_SIDE}). "
                         "Hạ xuống 1024 giúp nhanh hơn nhiều trên CPU.")
    ap.add_argument("--no-stream", action="store_true",
                    help="không in token khi đang sinh")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    import cv2

    buf = np.fromfile(args.image, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Không đọc được ảnh: {args.image}", file=sys.stderr)
        return 2

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    log(f"[1/3] Nạp {MODEL_ID} … (lần đầu phải tải model, có thể lâu)")
    eng = LightOnOcrEngine(max_side=args.max_side)

    import torch

    log(f"      xong sau {eng.load_seconds:.1f}s · {eng.n_params/1e9:.2f}B tham số"
        f" · dtype {eng.dtype} · thiết bị {eng.device}"
        f" · {torch.get_num_threads()} luồng")
    if eng.device == "cpu":
        log("      CẢNH BÁO: chạy CPU. Model card đo 5.71 trang/giây trên một H100;")
        log("      trên CPU một trang có thể mất vài phút tới vài chục phút.")

    log(f"[2/3] Ảnh {img.shape[1]}x{img.shape[0]} -> cạnh dài tối đa {eng.max_side}px")
    log(f"[3/3] Sinh tối đa {args.tokens} token…"
        + ("" if args.no_stream else " (chữ hiện dần bên dưới nghĩa là ĐANG CHẠY)"))
    log("-" * 60)

    t0 = time.time()
    md = eng(img, max_new_tokens=args.tokens, stream=not args.no_stream)
    dt = time.time() - t0

    n_tok = len(eng.processor.tokenizer(md)["input_ids"]) if md else 0
    log("-" * 60)
    log(f"Xong sau {dt:.1f}s · ~{n_tok} token · "
        f"{n_tok / dt if dt else 0:.2f} token/giây")
    if n_tok and dt:
        log(f"=> ước tính {MAX_NEW_TOKENS} token cho một trang đầy: "
            f"{MAX_NEW_TOKENS / (n_tok / dt) / 60:.1f} phút")

    if args.no_stream:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
