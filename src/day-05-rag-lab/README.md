# RAG Lab — chatbot naive RAG để học

Tool desktop **Python + CustomTkinter** dựng đúng một pipeline **naive RAG**, và
làm cho từng bước của nó nhìn thấy được: chunk nào được chọn, điểm bao nhiêu,
prompt cuối cùng trông ra sao.

Cố tình **không** có: viết lại câu hỏi, reranking, hybrid search, HyDE,
parent-document retrieval, truy hồi nhiều vòng. Đó là advanced RAG. Mục đích ở
đây là hiểu thật kỹ cái lõi trước.

## Cài & chạy

```bash
cd src/day-05-rag-lab
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py                      # mở GUI, đã nạp sẵn tài liệu mẫu
python selftest.py                 # 64 kiểm tra, không cần GUI
```

Tuỳ chọn, cài riêng khi cần (xem lý do trong `requirements.txt`):

```bash
python -m pip install sentence-transformers   # embedding ngữ nghĩa thật
python -m pip install anthropic               # bước GENERATE gọi Claude
python -m pip install pymupdf                 # đọc PDF
```

Chạy được đầy đủ mà **không cần API key và không cần mạng** — embedder TF-IDF và
chế độ "Chỉ truy hồi" hoạt động hoàn toàn cục bộ.

> Trên Windows, nếu `pip install` báo *"An Application Control policy has blocked
> this file"* thì đó là Smart App Control chặn `pip.exe` (file exe sinh mới,
> không có chữ ký). Gọi pip như một module — `python -m pip …` — là chạy được.

### Không cần trả tiền cho bất cứ thứ gì

Toàn bộ phần đáng học của tool — chunk, embed, truy hồi, biểu đồ điểm, bản đồ
vector, tab So sánh, tab Prompt gửi đi — **chạy cục bộ, miễn phí, không cần tài
khoản nào**. Chế độ mặc định là *Chỉ truy hồi* và nó không gọi ra ngoài.

Chỉ bước 5 (GENERATE) mới cần LLM, và nó **tuỳ chọn**. Nói thẳng: API Claude tính
tiền theo lượng dùng, không có gói miễn phí thường trực — nên nếu bạn không có
ngân sách, cứ để nguyên chế độ mặc định, không thiếu gì cả.

Thực ra bước GENERATE là bước **ít dạy được nhất** trong 5 bước: nó chỉ là nối
chuỗi rồi gửi đi (xem tab *Prompt gửi đi*). Chỗ RAG hay sai nằm ở bước 2–4, mà
mấy bước đó thì miễn phí hoàn toàn.

Muốn có câu trả lời thành văn mà vẫn miễn phí thì thay LLM khác vào
`answer_with_claude()` trong `rag_core.py` — hàm này chỉ nhận `(system, user)` và
trả về chuỗi, đổi ruột nó là xong, phần còn lại của pipeline không cần biết.

### Bước GENERATE — ba lựa chọn

Nút chọn ở mục **5 · GENERATE** (ghim đáy cột trái, luôn nhìn thấy):

| Chế độ | Cần gì | Ghi chú |
|---|---|---|
| **Truy hồi** (mặc định) | không cần gì | Nêu lại các đoạn lấy được, không gọi LLM |
| **Gemini** | `GEMINI_API_KEY` | Google AI Studio **có mức miễn phí** |
| **Claude** | `ANTHROPIC_API_KEY` | Trả phí theo lượng dùng |

Đặt key bằng **biến môi trường**, đừng viết vào file:

```bash
setx GEMINI_API_KEY "khoá-của-bạn"      # Windows, mở lại terminal sau khi chạy
export GEMINI_API_KEY="khoá-của-bạn"    # Linux/macOS
python -m pip install -U google-genai
```

Dòng chữ dưới ô nhập key hiện **✓ đã thấy** hay **✗ chưa thấy** biến môi trường
tương ứng, nên biết ngay là đã cấu hình đúng chưa mà không phải hỏi thử.

`.gitignore` của thư mục này chặn sẵn `.env`, `.env.*`, `*.key`. Nhưng cách chắc
nhất vẫn là **không tạo file chứa key nào cả** — để nguyên trong biến môi trường.

Gọi hỏng vì bất cứ lý do gì (chưa có key, hết hạn mức, mất mạng) thì tool nêu
nguyên nhân rồi **tự rơi về chế độ Truy hồi** thay vì ném traceback.

### Chi tiết bước gọi Claude (tuỳ chọn, trả phí)

Mặc định dùng **`claude-opus-5`** với `max_tokens=4096`. Trần token này chặn
**tổng** của phần suy nghĩ lẫn phần trả lời — model bật suy nghĩ mặc định, nên đặt
sát quá thì câu trả lời bị cụt; nếu chạm trần, tool ghi rõ cảnh báo dưới câu trả lời.

Không cần dán key vào ô bên trái nếu bạn đã có `ANTHROPIC_API_KEY` trong biến môi
trường hoặc đã `ant auth login` — để trống thì SDK tự dò theo thứ tự đó. Gọi hỏng
vì bất cứ lý do gì (chưa xác thực, hết hạn mức, mất mạng) thì tool nêu nguyên nhân
rồi **tự rơi về chế độ "Chỉ truy hồi"** thay vì ném traceback.

## Sơ đồ

![Pipeline RAG 5 bước](docs/diagrams/flowchart-rag-pipeline.svg)

Điều đáng để ý nhất trong sơ đồ: **câu hỏi phải đi qua đúng embedder đã dùng ở
bước 3**. Dùng khác nhau thì hai vector nằm ở hai không gian khác nhau, cosine
giữa chúng vô nghĩa — mà không có gì báo lỗi cả, chỉ là kết quả sai âm thầm.

<details>
<summary><b>Bẫy “tiêu đề mồ côi”</b> — vì sao chunk 9 ký tự lại được điểm 1.000</summary>

![Bẫy tiêu đề mồ côi](docs/diagrams/flowchart-orphan-heading.svg)

</details>

<details>
<summary><b>Naive RAG gãy ở đâu</b> — và advanced RAG vá bằng gì</summary>

![Naive vs advanced RAG](docs/diagrams/flowchart-naive-vs-advanced.svg)

</details>

<details>
<summary><b>Kiến trúc code</b> — ba tệp chia việc thế nào, luồng UI và luồng nền</summary>

![Kiến trúc RAG Lab](docs/diagrams/architecture-rag-lab.svg)

</details>

File nguồn `.drawio` nằm cạnh mỗi `.svg` trong `docs/diagrams/` — mở bằng draw.io
hoặc diagrams.net để sửa, rồi xuất lại:

```bash
drawio -x -f svg -b 12 --embed-svg-fonts false -o ten.svg ten.drawio
```

## Năm bước, không hơn

```
1. LOAD      tài liệu  → văn bản thuần
2. CHUNK     văn bản   → đoạn nhỏ
3. EMBED     mỗi đoạn  → một vector
4. RETRIEVE  câu hỏi   → vector → top-k gần nhất (cosine)
5. GENERATE  k đoạn    → nhét vào prompt → LLM
```

Sơ đồ trên cùng cửa sổ sáng theo đúng bước đang chạy.

| Tệp | Vai trò |
|---|---|
| `rag_core.py` | Cả 5 bước. Không phụ thuộc Tk — dùng lại được trong script. |
| `rag_viz.py` | Sơ đồ pipeline, biểu đồ điểm, bản đồ vector 2D. |
| `app.py` | Giao diện. |
| `selftest.py` | 64 kiểm tra, đồng thời là tài liệu chạy được. |

## Ba thứ nên nghịch trước

**1. Bẫy "tiêu đề mồ côi".** Đặt *Gộp chunk ngắn hơn* = 0, lập chỉ mục lại, hỏi
"RAG là gì?". Chunk hạng 1 sẽ là mẩu tiêu đề 9 ký tự với điểm **1.000 tuyệt đối**
— và hoàn toàn vô dụng. Bật lại lên 80 thì đoạn có nội dung thật lên hạng 1 với
điểm chỉ 0.250.

Không phải lỗi của cosine. Vector được chuẩn hoá về độ dài 1, nên chunk càng ít
từ thì mỗi từ khớp càng chiếm tỉ trọng lớn. **Điểm cao không có nghĩa là chunk
tốt.** Đây là lý do điểm số trần trụi rất dễ đánh lừa người mới.

**2. Hỏi câu tài liệu không trả lời được.** Bấm nút "Cách nấu phở bò". Naive RAG
vẫn vui vẻ trả về đủ k đoạn, chỉ khác là mọi thanh trong biểu đồ đều thấp lè tè.
**Nó không hề biết mình đang trượt** — đó là lý do phải tự đặt ngưỡng điểm.

**3. Tab So sánh.** Chạy 3 cách cắt × 2 embedder trên cùng bộ câu hỏi. Cột đáng
nhìn nhất là **tín/nhiễu**: điểm trung bình các câu trả lời được, chia cho điểm
câu lạc đề. Điểm tuyệt đối cao mà tỉ lệ này thấp thì vô dụng, vì không có ngưỡng
nào tách được "tìm thấy" khỏi "đang trượt".

## Đọc biểu đồ điểm

Thanh lục = lọt top-k, xám = bị loại, đường đứt đỏ = ngưỡng.

- **Vách dốc** sau hạng 1 → truy hồi dứt khoát, đáng tin.
- **Dốc thoai thoải** → đoạn thứ k chẳng hơn gì đoạn k+1, truy hồi mơ hồ.
  Chỉ số *chênh hạng 1–2* dưới khung chat đo đúng điều này.
- **Mọi thanh đều thấp** → tài liệu nhiều khả năng không chứa câu trả lời.

## Ba embedder

| | Cách hoạt động | Đánh đổi |
|---|---|---|
| **TF-IDF** | mỗi chiều là một từ, giá trị = tần suất × độ hiếm | Không cần mạng, minh bạch (xem được từ nào ăn điểm). Chỉ khớp **đúng mặt chữ**. |
| **Hashing** | băm từ vào số chiều cố định | Không cần fit. Có va chạm băm. Để làm mốc so sánh. |
| **Sentence-Transformers** | mạng nơ-ron nén nghĩa câu | Hiểu từ đồng nghĩa. Cần tải model lần đầu. |

Giới hạn cốt lõi của TF-IDF được khẳng định thẳng trong self-test: cosine giữa
"xe hơi" và "ô tô" bằng **đúng 0**. Chúng là hai chiều khác nhau, không có cầu
nối nào. Nếu cài được sentence-transformers, hãy hỏi cùng một câu ở cả hai
embedder rồi so bảng điểm — khác biệt rất rõ.

## Vì sao có chế độ "Chỉ truy hồi"

Nó không gọi LLM, chỉ nêu lại các đoạn lấy được. Có chủ đích: khi câu trả lời
sai, câu hỏi đầu tiên luôn là *"đoạn lấy về có đúng không?"*. Chế độ này trả lời
câu đó ngay, tách bạch lỗi **truy hồi** khỏi lỗi **sinh văn bản**. Gọi LLM khi
chưa chắc bước truy hồi là tự làm khó mình.

Tab **Prompt gửi đi** cho xem nguyên văn chuỗi được gửi. Toàn bộ phần "augmented"
của Retrieval-Augmented Generation chỉ là nối chuỗi — nhìn tận mắt một lần là hết
thấy huyền bí.

## Bản đồ không gian vector

Chiếu vector nhiều chiều xuống 2D bằng PCA. Ngôi sao vàng là câu hỏi, chấm lục là
đoạn được chọn.

Cần nói rõ: PCA vứt bỏ phần lớn số chiều (góc trên hình ghi rõ giữ lại bao nhiêu
phần trăm phương sai — với TF-IDF thường chỉ ~40%). **Hai chấm trông gần nhau
chưa chắc gần nhau thật.** Bảng điểm mới là sự thật; hình này chỉ để có cảm giác
về hình dạng không gian.

## Dùng lõi ngoài GUI

`rag_core.py` độc lập hoàn toàn với Tk:

```python
import rag_core as R

p = R.Pipeline(chunk_strategy="Theo đoạn", chunk_size=500,
               min_chunk_chars=80, top_k=4)
p.index([("ghi-chu.txt", open("ghi-chu.txt").read())])

r = p.ask("câu hỏi của bạn")
for h in r.hits:
    print(f"[{h.rank}] {h.score:.3f}  {h.chunk.preview()}")

system, user = R.build_prompt("câu hỏi của bạn", r.hits)
```

## Chọn tham số thế nào

Không có con số đúng cho mọi tài liệu, nhưng có hướng:

- **Chunk quá nhỏ** → thiếu ngữ cảnh, mô hình đọc xong vẫn không đủ để trả lời.
- **Chunk quá lớn** → embedding loãng, một vector phải gánh nhiều ý, điểm cosine
  kém phân biệt.
- **300–800 ký tự** là điểm khởi đầu hợp lý.
- **Chồng lấn** giảm rủi ro một ý bị chặt đôi, đổi lại kho vector phình to.
- **top-k lớn** cho nhiều ngữ cảnh hơn nhưng tốn token và dễ lẫn nhiễu.

Cách tốt nhất vẫn là mở tab So sánh, đổi tham số, rồi nhìn cột tín/nhiễu.

## Bước tiếp theo nếu muốn học advanced RAG

Naive RAG khớp câu hỏi với chunk bằng **một** phép so vector duy nhất. Ba chỗ nó
gãy, và cách advanced RAG vá:

| Naive RAG gãy khi | Advanced RAG thêm |
|---|---|
| người dùng hỏi bằng từ ngữ khác hẳn tài liệu | viết lại / mở rộng câu hỏi, HyDE |
| câu trả lời nằm rải rác nhiều chunk | tìm kiếm lai, parent-document retrieval |
| thứ hạng top-k không chuẩn | mô hình rerank chấm lại |
| câu hỏi cần suy luận nhiều bước | truy hồi nhiều vòng |

Mỗi kỹ thuật đó chỉ dễ hiểu khi đã thấy tận mắt chỗ naive RAG hụt hơi — mà đó
đúng là việc tool này sinh ra để làm.
