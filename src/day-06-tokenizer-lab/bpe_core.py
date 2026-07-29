"""
bpe_core.py — Byte-Pair Encoding viết từ đầu, ghi lại MỌI bước.

BPE thật sự chỉ có một vòng lặp:

    lặp N lần:
        đếm mọi cặp token liền nhau trong corpus
        gộp cặp xuất hiện nhiều nhất thành MỘT token mới

Hết. Cái làm nó khó hình dung không phải thuật toán, mà là hai thứ bị giấu:

  1. Nó chạy trên BYTE, không phải chữ cái. "ế" trong UTF-8 là 3 byte.
  2. Ranh giới token do TẦN SUẤT trong DỮ LIỆU HUẤN LUYỆN quyết định, không
     theo ngữ nghĩa và cũng không cố định theo ngôn ngữ.

Điểm 2 hay bị hiểu sai thành "tiếng Việt luôn tốn token hơn tiếng Anh". Không
đúng. Thử nghiệm trong selftest.py cho thấy cùng câu "Tiếng Việt có dấu":

    bộ mã hoá học từ corpus chỉ tiếng Anh  → 22 token, dấu vỡ thành byte trần
    bộ mã hoá học từ corpus cân bằng VI+EN →  9 token

Cùng một văn bản, chênh 2.4×. Ngôn ngữ không đổi — chỉ dữ liệu huấn luyện đổi.
Tiếng Việt đắt trên các mô hình thương mại vì corpus của chúng thiên về tiếng
Anh, chứ không phải vì bản thân tiếng Việt.

Mọi hàm ở đây trả về cả vết trung gian để dựng hình được.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ==========================================================================
# Tiền tách từ
# ==========================================================================

# Tách thành: số | chuỗi chữ cái | dấu câu | khoảng trắng.
# Khoảng trắng đứng trước được DÍNH vào từ theo sau (kiểu GPT-2), nên " chào"
# và "chào" là hai token khác nhau — đó là lý do thêm/bớt một dấu cách có thể
# đổi hẳn kết quả của mô hình.
_PAT = re.compile(r" ?\d+| ?[^\W\d_]+| ?[^\s\w]+|\s+", re.UNICODE)


def pretokenize(text: str) -> List[str]:
    """Cắt thô trước khi BPE làm việc. BPE không bao giờ gộp xuyên qua ranh giới này."""
    return [m.group() for m in _PAT.finditer(text) if m.group()]


def normalize_nfc(text: str) -> str:
    """
    Chuẩn hoá NFC. Với tiếng Việt đây là bước BẮT BUỘC, không phải tuỳ chọn.

    "nghiêng" gõ kiểu dựng sẵn (NFC) dài 7 ký tự; gõ kiểu tổ hợp (NFD) dài 8,
    vì dấu ngã tách thành một ký tự riêng. Hai chuỗi trông giống hệt trên màn
    hình nhưng `==` trả về False, và BPE cắt ra hai dãy token khác nhau.
    """
    return unicodedata.normalize("NFC", text)


# ==========================================================================
# Hiển thị byte
# ==========================================================================

# Ký hiệu thay cho khoảng trắng, xuống dòng, tab và byte lẻ.
#
# Bốn ký tự này bị ràng buộc bởi FONT chứ không phải bởi thẩm mỹ. Bộ ký hiệu
# "đúng chuẩn" cho việc này là ␣ (U+2423) ⏎ (U+23CE) ⇥ (U+21E5) ⟨⟩ (U+27E8/9),
# nhưng đã đo trên máy Windows: Consolas và Segoe UI KHÔNG có glyph nào trong
# số đó, còn Cascadia Code cũng thiếu ⟨⟩ và ⇥. Thiếu glyph thì Pillow vẽ ra ô
# vuông tofu — mà dải token chính là thứ người học nhìn nhiều nhất.
#
# · ¶ → ‹ › đều có mặt trong cả ba font, nên chọn bộ này.
SP = "·"        # khoảng trắng
NL = "¶"        # xuống dòng
TAB = "→"       # tab
RAW_OPEN = "‹"  # bọc quanh byte lẻ, ví dụ ‹e1›
RAW_CLOSE = "›"


def raw_byte(x: int) -> str:
    return f"{RAW_OPEN}{x:02x}{RAW_CLOSE}"


def bytes_to_display(b: bytes) -> str:
    """
    Byte → chuỗi đọc được. Byte lẻ không tạo thành ký tự UTF-8 hoàn chỉnh sẽ
    hiện dạng ‹e1› — chuyện này rất hay gặp giữa chừng quá trình gộp, và chính
    nó cho thấy token KHÔNG phải là chữ cái.
    """
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(raw_byte(x) for x in b)
    out = []
    for ch in s:
        if ch == " ":
            out.append(SP)
        elif ch == "\n":
            out.append(NL)
        elif ch == "\t":
            out.append(TAB)
        elif unicodedata.category(ch)[0] == "C":
            out.append(raw_byte(ord(ch)))
        else:
            out.append(ch)
    return "".join(out)


# ==========================================================================
# Cấu trúc dữ liệu
# ==========================================================================


@dataclass
class Merge:
    """Một lần gộp trong lúc huấn luyện."""
    rank: int                    # thứ tự học được — quyết định thứ tự áp lúc mã hoá
    pair: Tuple[int, int]
    new_id: int
    freq: int                    # số lần cặp này xuất hiện trong corpus
    piece: bytes                 # kết quả sau khi gộp
    left: bytes
    right: bytes
    vocab_size: int              # cỡ từ điển ngay sau lần gộp này
    corpus_tokens: int           # tổng token của corpus sau lần gộp này

    @property
    def display(self) -> str:
        return bytes_to_display(self.piece)

    @property
    def rule(self) -> str:
        return (f"{bytes_to_display(self.left)} + {bytes_to_display(self.right)}"
                f" → {bytes_to_display(self.piece)}")


@dataclass
class EncodeStep:
    """Một bước khi mã hoá một mảnh: áp một luật gộp."""
    rank: int
    pair_display: Tuple[str, str]
    result: str
    tokens_before: List[int]
    tokens_after: List[int]
    position: int                # vị trí đầu tiên bị gộp, để tô sáng


@dataclass
class TrainStats:
    n_docs: int = 0
    n_chars: int = 0
    n_bytes: int = 0
    n_words: int = 0
    vocab_size: int = 0
    tokens_start: int = 0        # tổng token khi mọi thứ còn là byte
    tokens_end: int = 0
    merges: int = 0

    @property
    def compression(self) -> float:
        return self.tokens_start / max(1, self.tokens_end)


# ==========================================================================
# Tokenizer
# ==========================================================================


class BPETokenizer:
    """
    BPE mức byte, đúng như GPT-2/GPT-4 làm, chỉ khác là nhỏ và đọc được.

    Từ điển khởi đầu luôn là 256 byte. Không có token <UNK>: mọi chuỗi trên
    đời đều mã hoá được, vì tệ nhất thì nó rơi về từng byte một.
    """

    def __init__(self) -> None:
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: List[Merge] = []
        self.ranks: Dict[Tuple[int, int], int] = {}   # cặp → thứ hạng
        self.pair_to_id: Dict[Tuple[int, int], int] = {}
        self.stats = TrainStats()
        self.trained = False

    # ------------------------------------------------------------------
    # Huấn luyện
    # ------------------------------------------------------------------

    def train(self, texts: Sequence[str], vocab_size: int = 400,
              progress=None, min_freq: int = 2) -> List[Merge]:
        """
        Học `vocab_size - 256` luật gộp từ corpus.

        Corpus được nén thành bảng {mảnh: số lần xuất hiện} rồi mới đếm cặp —
        một mảnh xuất hiện 500 lần chỉ cần duyệt một lần, nhân trọng số 500.
        Không có mẹo này thì corpus vừa vừa đã chạy rất chậm.
        """
        texts = [normalize_nfc(t) for t in texts]
        word_freq: Counter = Counter()
        for t in texts:
            word_freq.update(pretokenize(t))

        # mỗi mảnh → dãy id byte
        words: Dict[Tuple[int, ...], int] = {}
        for w, f in word_freq.items():
            words[tuple(w.encode("utf-8"))] = words.get(tuple(w.encode("utf-8")), 0) + f

        total_bytes = sum(len(t.encode("utf-8")) for t in texts)
        tokens_now = sum(len(k) * v for k, v in words.items())

        self.stats = TrainStats(
            n_docs=len(texts),
            n_chars=sum(len(t) for t in texts),
            n_bytes=total_bytes,
            n_words=sum(word_freq.values()),
            tokens_start=tokens_now,
        )

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self.ranks = {}
        self.pair_to_id = {}
        next_id = 256
        target = max(256, int(vocab_size))

        while next_id < target:
            pairs = self._count_pairs(words)
            if not pairs:
                break
            pair, freq = pairs.most_common(1)[0]
            if freq < min_freq:
                break   # không còn cặp nào đủ phổ biến để đáng gộp

            words = self._merge_words(words, pair, next_id)
            tokens_now -= freq

            left, right = self.vocab[pair[0]], self.vocab[pair[1]]
            self.vocab[next_id] = left + right
            self.ranks[pair] = len(self.merges)
            self.pair_to_id[pair] = next_id
            self.merges.append(Merge(
                rank=len(self.merges), pair=pair, new_id=next_id, freq=freq,
                piece=left + right, left=left, right=right,
                vocab_size=next_id + 1, corpus_tokens=tokens_now,
            ))

            next_id += 1
            if progress and next_id % 25 == 0:
                progress(next_id - 256, target - 256)

        self.stats.vocab_size = len(self.vocab)
        self.stats.tokens_end = tokens_now
        self.stats.merges = len(self.merges)
        self.trained = True
        return self.merges

    @staticmethod
    def _count_pairs(words: Dict[Tuple[int, ...], int]) -> Counter:
        pairs: Counter = Counter()
        for seq, f in words.items():
            for a, b in zip(seq, seq[1:]):
                pairs[(a, b)] += f
        return pairs

    @staticmethod
    def _merge_words(words: Dict[Tuple[int, ...], int], pair: Tuple[int, int],
                     new_id: int) -> Dict[Tuple[int, ...], int]:
        out: Dict[Tuple[int, ...], int] = {}
        a, b = pair
        for seq, f in words.items():
            if len(seq) < 2:
                out[seq] = out.get(seq, 0) + f
                continue
            merged: List[int] = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            key = tuple(merged)
            out[key] = out.get(key, 0) + f
        return out

    # ------------------------------------------------------------------
    # Mã hoá
    # ------------------------------------------------------------------

    def _encode_piece(self, piece: str) -> List[int]:
        """Mã hoá một mảnh: luôn gộp cặp có THỨ HẠNG NHỎ NHẤT trước."""
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            best_rank = None
            best_i = -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i < 0:
                break
            new_id = self.pair_to_id[(ids[best_i], ids[best_i + 1])]
            ids[best_i: best_i + 2] = [new_id]
        return ids

    def encode(self, text: str) -> List[int]:
        text = normalize_nfc(text)
        out: List[int] = []
        for piece in pretokenize(text):
            out.extend(self._encode_piece(piece))
        return out

    def encode_trace(self, piece: str) -> Tuple[List[int], List[EncodeStep]]:
        """
        Mã hoá một mảnh và ghi lại từng bước gộp — đây là phần để dựng hoạt hình.

        Thứ tự áp luật KHÔNG phải trái-sang-phải, mà theo thứ hạng học được:
        luật học sớm (cặp phổ biến hơn) luôn được áp trước, dù nó nằm ở đâu
        trong chuỗi.
        """
        piece = normalize_nfc(piece)
        ids = list(piece.encode("utf-8"))
        steps: List[EncodeStep] = []

        while len(ids) >= 2:
            best_rank = None
            best_i = -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i < 0:
                break

            pair = (ids[best_i], ids[best_i + 1])
            new_id = self.pair_to_id[pair]
            before = list(ids)
            ids[best_i: best_i + 2] = [new_id]
            steps.append(EncodeStep(
                rank=best_rank,
                pair_display=(bytes_to_display(self.vocab[pair[0]]),
                              bytes_to_display(self.vocab[pair[1]])),
                result=bytes_to_display(self.vocab[new_id]),
                tokens_before=before,
                tokens_after=list(ids),
                position=best_i,
            ))
        return ids, steps

    # ------------------------------------------------------------------
    # Giải mã
    # ------------------------------------------------------------------

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        return b"".join(self.vocab.get(i, b"") for i in ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_pieces(self, ids: Sequence[int]) -> List[str]:
        return [bytes_to_display(self.vocab.get(i, b"")) for i in ids]

    # ------------------------------------------------------------------
    # Lưu / nạp
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        data = {
            "merges": [[m.pair[0], m.pair[1], m.new_id, m.freq] for m in self.merges],
            "stats": self.stats.__dict__,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    def load(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.__init__()
        for rank, (a, b, nid, freq) in enumerate(data["merges"]):
            left, right = self.vocab[a], self.vocab[b]
            self.vocab[nid] = left + right
            self.ranks[(a, b)] = rank
            self.pair_to_id[(a, b)] = nid
            self.merges.append(Merge(rank, (a, b), nid, freq, left + right,
                                     left, right, nid + 1, 0))
        for k, v in (data.get("stats") or {}).items():
            setattr(self.stats, k, v)
        self.trained = True


# ==========================================================================
# Đo chi phí token
# ==========================================================================


@dataclass
class CostRow:
    label: str
    text: str
    chars: int
    utf8_bytes: int
    tokens: int

    @property
    def bytes_per_char(self) -> float:
        return self.utf8_bytes / max(1, self.chars)

    @property
    def chars_per_token(self) -> float:
        return self.chars / max(1, self.tokens)


def measure(tok: BPETokenizer, label: str, text: str) -> CostRow:
    text = normalize_nfc(text)
    return CostRow(label, text, len(text), len(text.encode("utf-8")),
                   len(tok.encode(text)))


# Cùng một nghĩa, hai thứ tiếng — dùng để so chi phí cho công bằng.
PARALLEL = [
    ("Xin chào, hôm nay bạn thế nào?",
     "Hello, how are you today?"),
    ("Mô hình ngôn ngữ không đọc chữ cái, nó đọc token.",
     "A language model does not read letters, it reads tokens."),
    ("Kích thước đoạn văn nên tính theo token chứ không theo ký tự.",
     "Chunk size should be counted in tokens, not characters."),
    ("Tiếng Việt có dấu tốn nhiều byte hơn trong bảng mã UTF-8.",
     "Vietnamese with diacritics costs more bytes in UTF-8."),
]


def compare_languages(tok: BPETokenizer) -> List[Tuple[CostRow, CostRow]]:
    return [(measure(tok, "VI", vi), measure(tok, "EN", en)) for vi, en in PARALLEL]


def letter_alignment(tok: BPETokenizer, word: str, letter: str) -> Dict[str, object]:
    """
    Vì sao mô hình đếm sai chữ cái.

    Với "strawberry" và chữ 'r': từ này thường bị cắt thành 2–3 token, và không
    token nào tương ứng với một chữ cái. Muốn đếm 'r', mô hình phải nhớ được
    từng token gồm những chữ nào — thông tin nó chưa bao giờ nhìn thấy trực tiếp.
    """
    ids = tok.encode(word)
    pieces = tok.token_pieces(ids)
    per_token = [p.lower().count(letter.lower()) for p in pieces]
    return {
        "word": word,
        "letter": letter,
        "tokens": pieces,
        "n_tokens": len(ids),
        "true_count": word.lower().count(letter.lower()),
        "per_token": per_token,
        "split_inside": any(len(p) > 1 for p in pieces),
    }


# ==========================================================================
# Corpus mẫu — đủ nhỏ để huấn luyện tức thì, đủ song ngữ để thấy khác biệt
# ==========================================================================

SAMPLE_VI = """
Mô hình ngôn ngữ không đọc chữ cái. Nó đọc token.
Token là mẩu văn bản mà bộ mã hoá cắt ra, và ranh giới giữa các mẩu do tần suất
quyết định chứ không theo nghĩa. Một từ phổ biến thường gọn trong một token,
còn từ hiếm bị vỡ thành nhiều mảnh.
Byte Pair Encoding bắt đầu từ hai trăm năm mươi sáu byte. Mỗi vòng lặp nó đếm
mọi cặp token đứng liền nhau rồi gộp cặp xuất hiện nhiều nhất thành một token
mới. Lặp đủ số vòng thì dừng.
Tiếng Việt có dấu nên tốn nhiều byte hơn trong bảng mã UTF-8. Một chữ cái có
dấu chiếm ba byte, trong khi chữ cái tiếng Anh chỉ chiếm một byte.
Vì thế cùng một câu, bản tiếng Việt thường tốn nhiều token hơn bản tiếng Anh.
Khi tính chi phí gọi mô hình, phải tính theo token chứ không theo ký tự.
Khi cắt tài liệu thành đoạn cho hệ thống truy hồi, cũng nên đo bằng token.
Bộ mã hoá học từ dữ liệu huấn luyện. Ngôn ngữ nào xuất hiện nhiều trong dữ liệu
thì được cắt gọn hơn, ngôn ngữ ít xuất hiện thì bị cắt vụn.
Khoảng trắng đứng trước từ được tính vào token của từ đó. Cho nên thêm hay bớt
một dấu cách có thể làm đổi hoàn toàn dãy token.
"""

SAMPLE_EN = """
A language model does not read letters. It reads tokens.
A token is a chunk of text produced by the tokenizer, and the boundaries between
chunks are decided by frequency, not by meaning. A common word usually fits in a
single token, while a rare word breaks into several pieces.
Byte Pair Encoding starts from two hundred fifty six bytes. On every iteration it
counts all adjacent token pairs and merges the most frequent pair into one new
token. It stops after a fixed number of iterations.
English letters take one byte each in UTF-8, so English text starts out shorter
than text in languages that use diacritics.
The tokenizer learns from its training data. A language that appears often in the
data gets packed tightly, while a rare language gets shattered into fragments.
The leading space belongs to the token of the following word. Adding or removing
a single space can change the whole token sequence.
Counting cost in characters is misleading. Cost is charged per token.
"""


def sample_corpus() -> List[Tuple[str, str]]:
    return [("mau-tieng-viet.txt", SAMPLE_VI.strip()),
            ("mau-tieng-anh.txt", SAMPLE_EN.strip())]
