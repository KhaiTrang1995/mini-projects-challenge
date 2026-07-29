# Tokenizer Lab — BPE chạy từng bước, nhìn thấy được

Tool desktop **Python + CustomTkinter** tự huấn luyện một bộ Byte-Pair Encoding
từ đầu, rồi **diễn hoạt từng lần gộp** để thấy nó thật sự chạy thế nào.

Kèm một reel 9:16 dùng lại đúng hệ `scene.js` sẵn có.

## Cài & chạy

```bash
pip install -r requirements.txt
python app.py          # mở GUI, đã nạp sẵn corpus mẫu
python selftest.py     # 81 kiểm tra, không cần GUI
```

Không cần mạng, không cần API key, không tải model. BPE tự huấn luyện trong
chưa tới một giây trên corpus mẫu.

## BPE thật ra chỉ có một vòng lặp

```
lặp N lần:
    đếm mọi cặp token liền nhau trong corpus
    gộp cặp xuất hiện nhiều nhất thành MỘT token mới
```

Hết. Cái làm nó khó hình dung không phải thuật toán, mà là hai thứ bị giấu: nó
chạy trên **byte** chứ không phải chữ cái, và ranh giới token do **tần suất
trong dữ liệu huấn luyện** quyết định.

| Tệp | Vai trò |
|---|---|
| `bpe_core.py` | BPE mức byte, ghi vết mọi lần gộp. Không phụ thuộc Tk. |
| `bpe_viz.py` | Dải token có hoạt hình gộp, đường cong nén, biểu đồ chi phí. |
| `app.py` | Giao diện. |
| `selftest.py` | 81 kiểm tra, đồng thời là tài liệu chạy được. |
| `scene.tokenizer.js` + `index.tokenizer.html` | Reel 9:16, engine giữ nguyên. |

## Mô phỏng: xem hai ô trượt vào nhau

Gõ văn bản rồi bấm **▶ Chạy mô phỏng**. Mỗi lần gộp đi qua ba giai đoạn:

1. hai ô sắp gộp **nhấp nháy viền vàng**
2. một **khung bao** hiện ra trùm cả cặp, khe hở giữa chúng khép lại
3. chúng thành **một ô**, các ô phía sau trượt trái lấp chỗ trống

Nút **◀ ▶** để tua tay từng bước khi muốn dừng lại soi kỹ.

Có một chi tiết dễ bỏ sót mà hoạt hình làm lộ ra ngay: thứ tự áp luật **không
phải trái sang phải**. Với `" ngôn"` các bước chạy là luật #2 tại vị trí 1, rồi
#38 tại vị trí 2, rồi #53 tại vị trí 0, rồi #105 tại vị trí 1 — vị trí nhảy qua
nhảy lại trong khi số luật thì luôn tăng. Luật học sớm hơn luôn được áp trước,
dù nó nằm ở đâu trong chuỗi. Self-test khẳng định thẳng tính chất này.

## Bốn thí nghiệm

**So hai bộ mã hoá** — cái đáng chạy trước nhất. Cùng chuỗi `"Tiếng Việt có dấu"`:

| bộ mã hoá học từ | token | cắt ra |
|---|---|---|
| corpus **chỉ tiếng Anh** | **22** | `T, i, ‹e1›, ‹ba›, ‹bf›, n, g, ·, V, i, ‹e1›, ‹bb›, …` |
| corpus **cân bằng VI+EN** | **9** | `T, iếng, ·, V, iệ, t, ·có, ·d, ấu` |

Trong bảng trên `·` là **khoảng trắng**, còn `‹e1›` là **một byte trần** chưa
ghép nổi thành ký tự. Hai ký hiệu này chọn theo font chứ không theo thẩm mỹ:
bộ "đúng chuẩn" ␣ ⏎ ⟨⟩ thì Consolas và Segoe UI đều không có glyph, vẽ ra
toàn ô vuông.

Cùng thuật toán, cùng cỡ từ điển, cùng văn bản. Khác duy nhất là corpus huấn
luyện. Với bộ học tiếng Anh, mỗi dấu thanh vỡ thành 3 byte trần vì không luật
gộp nào biết đến nó.

**Đây là chỗ cần nói cho đúng:** tiếng Việt không "đắt token" theo bản chất. Nó
đắt trên các mô hình thương mại vì corpus của chúng thiên về tiếng Anh. Nạp
corpus **Chỉ EN**, huấn luyện lại, rồi chạy **Chi phí VI vs EN** để thấy tỉ lệ
đảo chiều — trên corpus cân bằng tiếng Việt còn *rẻ hơn* tiếng Anh.

**Đếm chữ 'r' trong strawberry** — từ này cắt thành 8 token:
`s · t · ra · w · b · er · r · y`. Ba chữ 'r' nằm rải ở token 3, 6, 7 và không
token nào là một chữ 'r' đứng riêng. Mô hình không nhìn thấy chữ cái, chỉ thấy
id token — muốn đếm, nó phải nhớ được token nào chứa mấy chữ 'r', thông tin
không hề có trong đầu vào.

**Bẫy dấu cách** — `"token"`, `" token"`, `"  token"` là ba dãy token khác nhau,
vì khoảng trắng đứng trước được tính vào token của từ theo sau. Thêm hay bớt một
dấu cách trong prompt có thể làm đổi hẳn đầu vào của mô hình.

## Đọc đường cong nén

Số token của corpus giảm dần qua từng luật gộp, và **luôn cong xuống rồi phẳng
ra**. Đoạn phẳng nói lên điều quan trọng nhất khi chọn cỡ từ điển: thêm luật gộp
không còn giúp gì nữa, chỉ tổ phình bảng nhúng của mô hình.

Kéo thanh **vocab** rồi huấn luyện lại để tự tìm điểm gãy trên corpus của bạn.

## Nối ngược về RAG Lab

Ở RAG Lab tôi cho chỉnh kích thước chunk theo **ký tự**. Nhưng mô hình tính tiền
và giới hạn ngữ cảnh theo **token**. Trên corpus mẫu, tỉ lệ ký tự/token dao động
từ 1.3 tới 2.2 tuỳ câu — nghĩa là "chunk 500 ký tự" có thể là 230 token mà cũng
có thể là 380 token.

Sau khi nghịch tool này, đáng quay lại sửa `rag_core.py` để đo chunk bằng token.

## Về phần reel

`scene.tokenizer.js` dùng lại **nguyên xi** engine trong `scene.js` của bạn —
diff đúng 4 dòng, toàn bộ là icon mới (`quote`, `bytes`, `merge`). Chỉ `CONFIG`
là mới.

```bash
# xem trước
npx serve .        # rồi mở index.tokenizer.html
# dựng video
node capture.js    # cần đổi URL sang index.tokenizer.html
```

Bố cục bám đúng deck AHP act 2 đã chạy tốt: `nodeW: 270`, ba node hàng dưới ở
x = 250 / 540 / 830, hàng trên ở y=700, hàng dưới y=930, stat y=1180. Sơ đồ cao
601px nên `balance()` không phải thu nhỏ.

**Một cái bẫy đã gặp:** bộ đếm stat dùng `Math.round(value * e)`, nên `value`
bắt buộc phải là **số nguyên**. Tỉ lệ thật là 2.44× — viết `value: 2.4` sẽ hiện
ra `"2"`, còn viết `24` thì hiện `"24×"` và sai hoàn toàn. Deck này dùng
`value: 59, suffix: "% ÍT HƠN"` để vừa nguyên vừa đúng.

Mọi con số trên reel đều đo thật bằng `selftest.py`, không ước lượng.

## Điều template chưa làm được

Template `architecture-versus` của bạn dựng bằng node và dây, hợp để so **hai
kiến trúc**. Nó diễn tả tốt câu hỏi *"vì sao cùng câu lại ra số token khác
nhau"*, nhưng **không** diễn tả được vòng lặp gộp — thứ cần một dải token và
hoạt hình hai ô nhập một.

Đó là lý do phần mô phỏng nằm trong app chứ không nằm trong reel. Muốn đưa vòng
lặp gộp lên video thì cần thêm một primitive `strip` vào engine: một hàng ô có
`x`/`width` nội suy theo thời gian, cùng kiểu ba giai đoạn như `TokenStrip`
trong `bpe_viz.py`. Việc đó động vào `build()` và `choreograph()`, nên tôi để
riêng thay vì lẫn vào deck này.
