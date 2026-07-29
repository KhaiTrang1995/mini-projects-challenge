# Day 04 — ScanDoc · OCR tài liệu có hiệu ứng quét

Tool desktop nhỏ gọn: **Python + CustomTkinter + RapidOCR**. Ba chế độ quét cho ba
loại tài liệu khác nhau, kèm hiệu ứng quét kiểu máy scan chuyên dụng.

## Cài đặt

```bash
cd src/day-04-ocr-scandoc
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Lần chạy đầu RapidOCR tự tải model (~15 MB) nên hơi chậm, sau đó chạy offline hoàn toàn.

### Hai cái bẫy trên Windows

**`pip.exe` bị chặn** — nếu thấy:

```
Program 'pip.exe' failed to run: An Application Control policy has blocked this file
```

thì không phải venv hỏng. Smart App Control / Application Control chặn mọi `.exe`
không có chữ ký số, mà `pip.exe` trong venv là file được sinh mới nên không ký.
`python.exe` là bản copy vẫn giữ chữ ký gốc nên vẫn chạy — cứ gọi pip như một module:

```bash
python -m pip install ...          # thay cho: pip install ...
```

(Không cần tắt Smart App Control. Nó chỉ tắt được **một chiều**, muốn bật lại phải
cài lại Windows.)

**Chế độ toán trên Python mới** — `rapid_latex_ocr` chưa có bản cho Python 3.13/3.14,
nên nó được để ngoài `requirements.txt`: nếu nằm trong đó thì cả lệnh cài sẽ hỏng với
`No matching distribution found`, kể cả khi bạn không dùng chế độ toán. Cần thì cài
riêng, trên Python ≤ 3.12:

```bash
python -m pip install rapid_latex_ocr rapid-layout
```

## Đổi engine OCR

Engine chọn bằng biến môi trường `SCANDOC_ENGINE`, dùng chung cho cả app lẫn CLI:

| Giá trị | Engine | Trả về |
|---|---|---|
| `rapidocr` (mặc định) | RapidOCR, detector + recognizer | từng vùng chữ kèm polygon 4 điểm |
| `lightonocr` | [LightOnOCR-2-1B](https://huggingface.co/lightonai/LightOnOCR-2-1B), VLM end-to-end | markdown cả trang, **không có toạ độ** |

```bash
set SCANDOC_ENGINE=lightonocr        # Windows
export SCANDOC_ENGINE=lightonocr     # Linux/macOS
```

Muốn dùng model tự huấn luyện thì viết một class có `__call__(img) -> List[Box]` rồi
thêm vào `ocr_core.make_engine()` — phần còn lại của pipeline không quan tâm bên dưới
là engine nào.

### Đổi sang VLM thì mất gì

Khác biệt không nằm ở chất lượng đọc mà ở **hình dạng dữ liệu trả về**. VLM đọc cả
trang một lượt và nhả markdown, không nói được chữ nằm ở đâu trên ảnh. Ba thứ dựng
trên toạ độ vì vậy ngừng hoạt động:

- hiệu ứng quét lộ dần từng vùng chữ — không còn box nào để lộ
- chế độ bản vẽ đánh số vùng chữ lên ảnh và bảng đối chiếu
- `build_blocks()` đoán tiêu đề/đoạn theo chiều cao và vị trí box

Bù lại VLM trả markdown đã sắp xếp sẵn nên không cần đoán bố cục nữa:
`PageResult.markdown` giữ chuỗi đó, `blocks_from_markdown()` parse ngược về `Block[]`
để hai hàm xuất chạy y như cũ. Xuất `.md` và HTML A4 vẫn hoạt động bình thường.

LightOn có bản `LightOnOCR-2-1B-bbox` được ghi là kèm bounding box. Nếu bản đó trả toạ
độ theo từng vùng chữ thì map ngược về `Box` được và giữ lại đủ tính năng — **chưa
kiểm chứng định dạng output của nó**.

Cài đặt để tuỳ chọn này (venv riêng, torch + transformers ~2–3GB):

```bash
python -m venv .venv-vlm
.venv-vlm\Scripts\activate
python -m pip install -r requirements-lightonocr.txt
python engine_lightonocr.py anh.png     # thử độc lập, không cần động vào app
```

## Chạy bằng Docker (bản dòng lệnh)

Dùng khi không muốn đụng vào Python trên máy thật, hoặc cần OCR hàng loạt / chạy trên
server. Đây là **bản headless** — xem phần *Giới hạn* bên dưới.

```bash
cd src/day-04-ocr-scandoc
mkdir in out
docker compose build           # lần đầu 5–10 phút: kéo onnxruntime + nướng sẵn model vào image
# bỏ ảnh / PDF vào ./in rồi:
docker compose run --rm scandoc
```

Kết quả `.md` và `.html` khổ A4 hiện ra trong `./out`. Đổi tuỳ chọn thì truyền thẳng
tham số CLI:

```bash
docker compose run --rm scandoc /data/in -o /data/out --mode drawing --multi-angle
docker compose run --rm scandoc /data/in -o /data/out -f md html txt json
docker compose run --rm scandoc --help
```

Image tải sẵn model ONNX lúc build nên container chạy **offline hoàn toàn**, và ghi
file bằng user `1000` chứ không phải root.

Không cần Docker thì chạy thẳng CLI cũng được — `cli.py` chỉ import `ocr_core` và
`exporters`, không đụng Tk:

```bash
python cli.py anh.png
python cli.py thu-muc/ --mode drawing --multi-angle -f md html
python cli.py *.pdf --merge -o ket-qua/
```

### Giới hạn: giao diện không đóng gói vào Docker

Container không có màn hình, muốn hiện cửa sổ Tk phải dựng thêm X server và
forward `DISPLAY`. Quan trọng hơn: **Ctrl+V lấy ảnh từ clipboard của máy thật không
đi xuyên qua được X11 forwarding** — tức là mất đúng tính năng tiện nhất. Nên bản GUI
chạy native trong venv, còn Docker lo phần headless.

## Kiến trúc

![Kiến trúc ScanDoc](docs/diagrams/architecture-scandoc.svg)

Ba ranh giới đáng nhớ: **luồng UI** không bao giờ gọi OCR trực tiếp, **luồng nền** không
bao giờ đụng vào widget Tk, và hai bên chỉ nói chuyện qua một `queue.Queue` — UI đọc nó
mỗi 60ms trong `_poll()`. Nhờ vậy cửa sổ vẫn vẽ được hiệu ứng quét 60fps trong lúc
RapidOCR đang chạy.

Phần lõi (`ocr_core.py`, `exporters.py`) không import Tk nên tách ra dùng cho script
dòng lệnh được ngay.

<details>
<summary><b>Pipeline OCR một trang</b> — <code>run_page()</code></summary>

![Pipeline OCR](docs/diagrams/flowchart-ocr-pipeline.svg)

</details>

<details>
<summary><b>Pipeline xuất tài liệu</b> — PageResult → .md / HTML A4 → PDF</summary>

![Pipeline xuất tài liệu](docs/diagrams/flowchart-export-pipeline.svg)

</details>

<details>
<summary><b>Luồng một lần quét</b> — UI ↔ queue ↔ luồng nền theo thời gian</summary>

![Sequence một lần quét](docs/diagrams/sequence-scan-flow.svg)

</details>

File nguồn `.drawio` nằm cạnh mỗi `.svg` trong `docs/diagrams/` — mở bằng draw.io /
diagrams.net / extension VS Code để sửa, rồi xuất lại SVG:

```bash
drawio -x -f svg -b 12 --embed-svg-fonts false -o ten-so-do.svg ten-so-do.drawio
```

## Giao diện

Dùng chung design tokens với landing page `index.html` ở gốc repo — màu, bán kính,
typography đều lấy từ đó và gom vào `theme.py` dưới dạng cặp `(light, dark)`, nên gán
thẳng vào widget CustomTkinter là tự đổi theo appearance mode. Nút ☀/☾ góc trên trái
đổi theme ngay trong lúc chạy (không nhớ giữa các lần mở app).

Font web (Space Grotesk / Instrument Sans / IBM Plex Mono) hiếm khi có sẵn trong hệ
thống nên `theme.family()` dò danh sách font đã cài rồi lùi dần theo đúng thứ tự dự
phòng của CSS.

Nhóm nút chọn chế độ được dựng tay thay vì `CTkSegmentedButton`: widget gốc chỉ có một
`text_color` dùng chung cho cả nút đang chọn lẫn không chọn, nên ở theme sáng chữ chìm
hẳn vào nền accent.

## Ba chế độ

| Chế độ | Xử lý bên trong | Dùng cho |
|---|---|---|
| **Văn bản** | khử nghiêng tự động, san nền, CLAHE | trang scan, ảnh chụp tài liệu |
| **Tài liệu toán** | tách vùng công thức → `rapid_latex_ocr` → LaTeX, phần còn lại OCR thường | đề thi, giáo trình, bài giải |
| **Bản vẽ / đồ thị** | CLAHE mạnh + unsharp mask + phóng to 1.5–2×, quét 0°/90°/270° rồi gộp | bản vẽ kỹ thuật, sơ đồ, biểu đồ |

Điểm mấu chốt của chế độ bản vẽ là **quét đa hướng**: chữ trên bản vẽ hay xoay dọc,
RapidOCR chỉ đọc được chữ ngang. Tool xoay ảnh 3 lần, OCR từng lượt, ánh xạ toạ độ
về ảnh gốc rồi khử trùng lặp bằng IoU (giữ box điểm cao hơn).

## Hiệu ứng quét

Vệt sáng chạy dọc trang, vùng đã quét sáng rõ lên còn vùng chưa quét mờ xám kèm lưới
ngắm, các hộp chữ nhận dạng được hiện dần khi vệt sáng đi qua — hai hộp vừa lộ ra được
tô đậm hơn rồi mờ lại. Mép phải có thanh tiến độ chạy theo đầu quét.

Vệt sáng gồm 3 lớp: hào quang rộng phía sau, lõi trắng chói, và một vạch "echo" mảnh
bám ngay sau lõi. Cách làm: dựng sẵn hai phiên bản ảnh (`bright` / `dim`) rồi mỗi khung
chỉ `paste` phần đã quét — nên chỉ tốn **~2.8 ms/khung** ở 540×720, dư sức 60fps. Vệt
sáng, khung ngắm, lưới và lớp hộp kết quả đều dựng sẵn một lần, không vẽ lại mỗi khung.

Hiệu ứng luôn dùng biến thể accent tươi (`#3dbdb5`) ở cả hai theme: nó vẽ trên nền ảnh
đã bị dim tối nên bản accent của theme sáng (`#0d6e6e`) nhìn không ra vệt sáng.

Animation chạy lặp trong lúc OCR làm việc ở luồng nền, khi có kết quả thì lượt quét
đang chạy trở thành lượt "hiển thị kết quả" rồi dừng ở khung cuối.

## Nhận dạng công thức

Hai đường:

1. **Tự động** — bật chế độ *Tài liệu toán*. Nếu có `rapid-layout` thì dùng model
   layout để dò vùng `equation`; không có thì dùng heuristic (mật độ ký hiệu toán,
   dòng căn giữa, tỉ lệ chữ cái) để đoán dòng nào là công thức.
2. **Thủ công** — bấm **✎ Chọn vùng công thức**, kéo chuột khoanh đúng công thức.
   Cách này chính xác nhất và luôn hoạt động, kể cả khi heuristic bỏ sót.

Kết quả LaTeX nằm ở tab **LaTeX**, còn tab **Markdown** ghép cả chữ lẫn công thức
theo đúng thứ tự đọc (công thức đứng riêng dòng thì bọc `$$…$$`).

## Xuất kết quả

OCR chỉ trả về các dòng rời rạc. `exporters.build_blocks()` đoán lại bố cục trước khi
xuất: dòng cao hơn hẳn trung vị → tiêu đề, dòng khớp `- / 1. / a)` → gạch đầu dòng,
các dòng còn lại nối thành đoạn và chỉ ngắt khi gặp dòng kết thúc sớm so với mép phải.
Chữ bị gạch nối cuối dòng được nối liền lại.

### Nạp tài liệu

| Cách | Nhận được gì |
|---|---|
| **Mở tệp…** | một ảnh hoặc PDF nhiều trang |
| **Mở thư mục ảnh…** | mọi ảnh trong thư mục, xếp theo tên, mỗi ảnh một trang |
| **Ctrl+V** hoặc nút **📋 Dán ảnh** | ảnh đang nằm trong clipboard (ảnh chụp màn hình, ảnh copy từ trình duyệt), hoặc file ảnh/PDF được copy trong Explorer |

Ảnh dán vào được đặt tên `anh-dan-HHMMSS` để file xuất ra không đè lên nhau. Khi con
trỏ đang nằm trong một ô văn bản thì Ctrl+V vẫn dán chữ như bình thường — phím không
bị nuốt.

## Xuất kết quả — chi tiết

| Đường ra | Nội dung |
|---|---|
| 4 tab trong app | **Văn bản** (`.txt`), **Markdown** (`.md`), **LaTeX** (`.tex`), **JSON** (`.json` — toạ độ 4 điểm, score, kind, góc phát hiện của từng box) |
| **Lưu…** | lưu đúng nội dung tab đang mở, tự chọn nơi lưu |
| **⤓ .md** | ghép *toàn bộ* trang đã quét thành một file Markdown |
| **⤓ HTML A4** | xuất HTML khổ A4 rồi mở luôn trình duyệt |
| **📂** | mở thư mục kết quả |

Thư mục kết quả mặc định là `untrack/output/` ở gốc repo nếu tìm thấy (đã được
`.gitignore` nên file xuất ra không lọt vào commit), không thì `./output/` cạnh app.
File không bao giờ bị ghi đè — trùng tên thì thêm hậu tố `-2`, `-3`.

### Bản vẽ kỹ thuật — in ra thì phải kèm hình

Với bản vẽ, **hình mới là nội dung**; chữ chỉ là kích thước rời rạc (`40`, `R3`,
`Ø200`…) nên gộp thành đoạn văn là vô nghĩa. Vì vậy chế độ *Bản vẽ / đồ thị* xuất
khác hẳn hai chế độ kia:

| | Văn bản / Toán | Bản vẽ / đồ thị |
|---|---|---|
| Ảnh trang | không | **nhúng vào tài liệu**, có vẽ khung + đánh số từng vùng chữ |
| Phần chữ | đoạn văn, tiêu đề, danh sách | **bảng** `# · nội dung · tin cậy · góc` |
| Hướng giấy | dọc | tự chuyển **ngang** nếu ảnh nằm ngang |

Số trên ảnh khớp với cột `#` của bảng, nên nhìn bản in là đối chiếu được ngay chỗ nào
trên bản vẽ ra con số nào — và thấy luôn chỗ nào OCR đọc sai.

Trong app đây là ô **Kèm ảnh trang khi xuất**, tự bật khi chọn chế độ *Bản vẽ*. Ở CLI:

```bash
python cli.py ban-ve.jpg --mode drawing --multi-angle       # mặc định đã kèm ảnh + bảng
python cli.py ban-ve.jpg --mode drawing --no-image          # chỉ lấy chữ
python cli.py tai-lieu.png --with-image                     # kèm ảnh cho cả tài liệu chữ
```

Ảnh nhúng vào HTML dưới dạng data URI (file `.html` vẫn tự chứa, gửi đi một mình vẫn
xem được), thu nhỏ tối đa còn 1800px và tự chọn PNG hay JPEG tuỳ bên nào nhẹ hơn —
nét vẽ kỹ thuật thì PNG nhỏ hơn nhiều. Riêng `.md` không nhúng được nên ảnh được ghi
ra file `.png` nằm cạnh và link tương đối.

Một lưu ý về độ chính xác: RapidOCR đọc ký hiệu **Ø thành số 0** (`Ø14` → `014`,
`Ø60` → `060`). Đây là giới hạn của bộ ký tự trong model, không sửa được bằng tham số
— nhưng vì ảnh gốc nằm ngay trong bản in nên vẫn đối chiếu bằng mắt được.

### HTML khổ A4

Xem trên màn hình là một tờ A4 đúng tỉ lệ (210×297mm) trên nền xám, có thanh công cụ
với nút **In / Lưu PDF**. Khi in thì `@media print` bỏ thanh công cụ, gỡ padding của tờ
giấy để `@page { size: A4 }` nắm quyền canh lề, và mỗi trang OCR bắt đầu ở một trang
giấy mới.

Hai đường ra PDF đều chạy được:

```bash
# 1. mở file rồi Ctrl/Cmd + P → "Lưu dưới dạng PDF" (app tự mở sẵn)
# 2. hoặc WeasyPrint — bản này còn dựng được cả số trang ở footer
weasyprint ket-qua-a4.html ket-qua.pdf
```

CSS được giữ trong phạm vi WeasyPrint hiểu được (`@page` margin box, `break-inside`,
flexbox chỉ dùng ở thanh công cụ vốn bị ẩn khi in). Công thức LaTeX được bọc MathJax
qua CDN nên chỉ render đẹp khi mở bằng trình duyệt có mạng; WeasyPrint không chạy JS
nên sẽ in ra mã LaTeX thô trong khung mono.

## Cấu trúc

```
app.py           giao diện CustomTkinter, luồng nền, chọn vùng bằng chuột
theme.py         design tokens (light/dark) lấy từ index.html + dò font hệ thống
ocr_core.py      engine wrapper, tiền xử lý, quét đa hướng, công thức
exporters.py     dựng lại bố cục tài liệu -> Markdown / HTML A4
scan_anim.py     bộ dựng hiệu ứng quét + bộ điều khiển animation
docs/diagrams/   sơ đồ kiến trúc (.drawio nguồn + .svg đã xuất)
```

`ocr_core.py` không phụ thuộc Tk nên dùng lại được cho script dòng lệnh:

```python
import cv2, ocr_core as core
eng = core.TextEngine()
res = core.run_page(cv2.imread("banve.png"), eng, mode="drawing", multi_angle=True)
print(core.to_text(res))
```

## Tinh chỉnh

- **Bỏ sót chữ mờ** → hạ *Ngưỡng tin cậy* xuống 0.3, bật *Tăng cường ảnh*.
- **Ra nhiều rác** → nâng ngưỡng lên 0.6–0.7.
- **Bản vẽ chữ rất nhỏ** → sửa hệ số phóng to trong `enhance_drawing()` (đang 1.5–2×).
- **Quét đa hướng chậm 3×** → chỉ bật khi bản vẽ thật sự có chữ dọc.
- **Dòng bị dính/tách sai** → chỉnh hệ số `0.62` trong `sort_reading_order()`.

## Lưu ý

- RapidOCR nhận diện tiếng Việt tốt với model mặc định; muốn chuẩn hơn có thể trỏ
  sang model `PP-OCRv4` riêng qua tham số khởi tạo của `RapidOCR`.
- API RapidOCR đổi khá nhiều giữa các phiên bản, `TextEngine` đã bọc sẵn cả nhánh
  `rapidocr` (2.x/3.x) lẫn `rapidocr_onnxruntime` (1.x) nên cài bản nào cũng chạy.
- Đường dẫn tiếng Việt có dấu đọc được nhờ dùng `np.fromfile` + `cv2.imdecode`
  thay cho `cv2.imread`.
