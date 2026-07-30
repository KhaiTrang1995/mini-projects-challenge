# Day 07 — Flip Grid

**Xoè cả bàn tay ra rồi đưa qua lại** trước camera: các ô **ngay quanh bàn tay**
tách ra và **lật tại chỗ**, rồi tự lật về sau nửa giây.

Lật không đổi cảnh vật. Mặt sau của ô là **chính ô đó soi ngược** — cùng cảnh,
cùng vị trí, chỉ nhìn từ phía bên kia. Phần màn hình còn lại không đụng tới.

Giơ tay đứng yên thì không có chuyện gì xảy ra. Nắm tay lại cũng vậy.

Clone từ **day 02 (Hand Tracking Portal)** — giữ nguyên bộ bám tay MediaPipe và
cách đếm ngón duỗi, bỏ phần dựng khung tứ giác từ hai tay.

## Cài & chạy

```bash
pip install -r requirements.txt
python main.py          # cần webcam
python selftest.py      # 89 kiểm tra, KHÔNG cần webcam
```

Lần chạy đầu tự tải `hand_landmarker.task` (~7.8 MB) vào `models/`.

| Phím | Việc |
|---|---|
| `q` / `Esc` | thoát |
| `[` / `]` | lưới thưa / dày hơn (8×5 → 32×18, mặc định 20×11) |
| `r` | trả mọi ô về mặt gốc ngay |
| `g` | chế độ soi lưới — bình thường **không kẻ viền ô** |
| `d` | ẩn/hiện khung xương bàn tay (tắt đi khi quay video sạch) |

## Mặt sau lấy đúng từ chỗ của ô

```python
roi = frame[tile.y:tile.y + tile.h, tile.x:tile.x + tile.w]
return cv2.flip(roi, 1) if tile.face == 1 else roi
```

Hết. Mặt sau chỉ dùng **pixel bên trong ô đó**, không vay chỗ nào khác trên
khung hình. Đúng như lật một tấm thẻ: cảnh không đổi, chỗ không đổi, chỉ là
nhìn từ mặt bên kia.

Bản trước dựng mặt sau bằng hiệu ứng chạy trên **cả khung hình** — 8 kiểu
thermal, invert, neon-edges… Cách đó sai hai chỗ:

- ô lật xong thì cảnh trong ô **đổi hẳn màu**, không còn là "lật" nữa
- với mặt sau kiểu soi gương, ô ở mép trái lật xong lại hiện nội dung của mép
  phải — **cảnh vật nhảy chỗ**

Bỏ luôn `faces.py` cùng cả 8 hiệu ứng và hai phím `n`/`p`. Ghép hình nhờ đó
xuống còn **0.4 ms** một khung khi lưới đứng yên, và không còn phải dựng một
khung hình phụ mỗi frame.

## Chỉ lật quanh bàn tay

Hiệu ứng bám theo bàn tay, không loang ra cả màn hình. Hai con số quyết định
điều đó:

| | mặc định | tăng lên thì |
|---|---|---|
| `BRUSH_SPAN_FACTOR` | `0.85` × bề ngang bàn tay | quầng lật rộng ra |
| `hold_seconds` | `0.5 s` | vệt tay kéo dài thành mảng lớn |

Đo thật (`selftest.py` mục 7): cho một bàn tay quét hết chiều ngang màn hình
trong 3 giây trên lưới 20×11, **lúc đông nhất cũng chỉ 42/220 ô — 19% lưới**
đang bị đụng. Nâng `hold_seconds` lên 3 giây thì con số đó thành 63 ô (29%).
Bỏ tay ra vài giây là lưới sạch trơn.

Bản trước có `space` và chụm ngón để bắn sóng lật **cả màn hình** — đã bỏ hẳn,
cùng với `flip_all()`, `is_pinching` và `PinchLatch`. Cần lại thì lấy nguyên
trong `src/day-02-hand-tracking-portal/portal/hand_math.py`.

## Ba điều kiện, thiếu một là không lật

| | đo bằng | ngưỡng |
|---|---|---|
| thấy tay | MediaPipe HandLandmarker | — |
| **xoè đủ 5 ngón** | `finger_extension_flags` — copy từ day 02 | `NEED_FINGERS = 5` |
| **đang di chuyển** | tốc độ lòng bàn tay | `MOVE_SPAN_PER_SEC = 1.6` |

Không có điều kiện chuyển động thì chỉ cần giơ tay đứng im là lưới đã lật lấm
tấm, chưa kịp làm gì đã loạn hết màn hình.

Ngưỡng tốc độ tính theo **bề ngang bàn tay mỗi giây**, không phải pixel mỗi
giây. Đứng gần camera thì bàn tay to, cùng một cú vẫy sinh ra nhiều pixel hơn
hẳn — lấy pixel làm ngưỡng thì đứng gần quét khẽ cũng ăn, còn đứng xa vẫy gãy
tay vẫn không ăn.

`finger_extension_flags` so khoảng cách **tới cổ tay**, không so toạ độ `y`:
ngón duỗi thì đầu ngón xa cổ tay hơn khớp giữa. Nhờ vậy vẫn đúng khi bàn tay
nghiêng hay chúc xuống, còn so theo `y` thì quay tay ngang một cái là sai hết.

Bàn tay vẽ dạng **khung xương**, nối landmark thành đốt ngón — không chấm tròn
lên đầu ngón. Chấm tròn che mất chính đầu ngón tay và trông như một lớp giao
diện dán đè lên; khung xương thì đọc ra ngay "máy đang thấy bàn tay như thế
này", và tự nó cho biết ngón nào đang duỗi ngón nào đang gập.

Khung xương **xám mảnh khi chưa đủ điều kiện**, cam đậm khi quét được; dòng
trạng thái nói thẳng đang thiếu cái gì (`xoè cả bàn tay ra (3/5 ngón)` /
`đưa tay qua lại để quét`). Không có hai thứ này thì người dùng vẫy mãi không
thấy gì mà chẳng hiểu tại sao.

## Lật xong tự quay về

Ô nằm ở mặt sau `hold_seconds = 0.5 s` rồi tự lật về mặt gốc.

Lật về là việc **nội bộ**, không hỏi cooldown — cooldown chỉ để chặn *bàn tay*
kích hoạt lại quá dày. Đặt `hold_seconds = 0` thì ô nằm lì ở mặt sau, không bao
giờ về.

## Lật mà không cần 3D

Cả hiệu ứng gói trong một dòng:

```python
bề_ngang_hiển_thị = bề_ngang_gốc × |cos(tiến_độ × π)|
```

Tiến độ chạy 0 → 1. Ở mốc 0.5 thì `cos = 0`, ô mỏng như sợi chỉ — đúng khoảnh
khắc tấm thẻ quay nghiêng đúng cạnh về phía người xem. Qua mốc đó thì đổi mặt.
Không ma trận 3D, không phép chiếu phối cảnh, chỉ một phép `cv2.resize` theo
chiều ngang.

**Chỗ dễ làm ẩu:** đổi mặt ngay lúc tay chạm vào. Làm vậy sẽ thấy ô đổi nội
dung *trước* rồi mới co lại — hỏng hẳn ảo giác, trông như ô bị nhấp nháy chứ
không phải đang lật. Phải đổi đúng lúc bề ngang bằng 0. `selftest.py` mục 3
kiểm thẳng tính chất này ở bốn bước thời gian khác nhau: lúc đổi mặt, ô luôn
phải mỏng hơn 55% bề ngang gốc.

Ngoài phép co còn hai thứ nữa, thiếu là hết ra lật:

- **tối dần khi nghiêng** — mặt nghiêng hứng ít sáng hơn, hệ số `0.45 + 0.55×scale`
- **một vạch sáng lúc mỏng nhất** — mắt đọc vạch đó là *cạnh tấm thẻ*

Và một thứ **không** được thêm vào: **đường viền ô**. Bản đầu có kẻ viền quanh
ô đã lật, nhìn ra ngay là hiệu ứng phần mềm — mắt bám vào cái viền chứ không
đọc ra tấm thẻ đang quay. Bỏ hết đi thì ranh giới vẫn tự hiện ngay lúc cần
nhất: ô đang lật hở ra nền tối hai bên.

Ô đã lật xong thì gần như chìm hẳn vào khung hình — đúng ý đồ. Trên vùng ảnh
phẳng nó không khác gì, còn ở chỗ có chi tiết thì thấy rõ phần trong ô soi
ngược so với xung quanh.

## Sóng lật chạy theo tay

Ô nào có tâm nằm trong bán kính cọ thì lật, nhưng lật **muộn dần theo khoảng
cách**: ô ngay dưới ngón tay đi trước, ô ngoài rìa theo sau. Đó là thứ biến một
mảng ô lật đồng loạt thành gợn sóng chạy theo bàn tay.

Bán kính cọ không cố định mà tính theo **bề ngang bàn tay đo được**
(`hand_span × 0.85`). Đưa tay lại gần camera thì vệt quét rộng ra, lùi xa thì
hẹp lại — cảm giác "chạm" giữ nguyên dù đứng gần hay xa.

Cọ gồm **5 đầu ngón + tâm lòng bàn tay**, không phải mỗi tâm bàn tay. Chỉ lấy
tâm thì xoè ngón ra cũng quét y hệt nắm đấm.

## Cooldown, thứ không có thì hỏng

Không có cooldown, giữ tay đứng yên một chỗ là ô lật liên tục 30 lần mỗi giây —
thành ra nhấp nháy. Mỗi ô sau khi lật bị khoá `0.35 s`. Self-test đo thẳng:
**tay đứng yên 2 giây chỉ lật 2–4 lần**, không phải 120 lần theo số khung hình.

Thời gian tính bằng **giây, không phải khung hình**. Camera rời rạc lắm; chạy
theo khung hình thì máy yếu lật chậm hẳn đi.

## Tệp

| Tệp | Vai trò |
|---|---|
| `flipgrid/grid.py` | Máy trạng thái lật. Thuần Python, không đụng OpenCV. |
| `flipgrid/render.py` | Mặt sau, co ngang, tối dần, vạch cạnh, khung xương tay. |
| `flipgrid/hand_math.py` | Đếm ngón duỗi, đo tốc độ tay, điểm cọ. |
| `flipgrid/hand_tracker.py` | MediaPipe Tasks — **copy nguyên từ day 02**. |
| `flipgrid/hud.py` | Bảng thông tin. |
| `selftest.py` | 89 kiểm tra, chạy được mà không cần webcam. |

## Chi phí

Đo trên khung 1280×720, CPU (`selftest.py` mục 14):

| | ms/khung |
|---|---|
| ghép hình, lưới đứng yên | **0.4** |
| ghép hình, cả 84 ô cùng lật | **0.8** |

Rẻ vì **ô nào còn nguyên mặt trước và không lật thì không đụng vào** — chi phí
tỉ lệ với số ô *đang động*, không phải tổng số ô. Và vì mặt sau chỉ là một
`cv2.flip` trên đúng vùng ô, không phải một khung hình phụ dựng lại mỗi frame.

## Khác day 02 chỗ nào

| | Day 02 | Day 07 |
|---|---|---|
| cần mấy tay | đúng 2 | 1 hoặc 2, có bao nhiêu dùng bấy nhiêu |
| cử chỉ | giơ tay là chạy | phải xoè 5 ngón **và** đang di chuyển |
| vùng hiệu ứng | một tứ giác từ 4 đầu ngón | quầng ô quanh bàn tay, ≈19% lưới |
| làm gì với ảnh | thay bằng hiệu ứng | **không thay** — chỉ lật tại chỗ |
| trạng thái | không — thả tay là mất | có, nhưng tự hết sau 0.5 s |
| đếm ngón duỗi | có, dùng để chọn hiệu ứng | **dùng lại nguyên** làm cổng kích hoạt |
| chụm ngón | hai tay cùng chụm = đổi hiệu ứng | bỏ — không còn hiệu ứng toàn màn hình |
