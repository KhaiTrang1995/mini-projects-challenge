"""
selftest.py — kiểm chứng lõi Tokenizer Lab, không cần GUI.

    python selftest.py

Ngoài bắt lỗi, các bài dưới đây còn là tài liệu chạy được: mỗi bài khẳng định
một tính chất mà người học nên nắm về BPE.
"""

from __future__ import annotations

import sys
import unicodedata
from typing import List

import bpe_core as B

# Console Windows mặc định là cp1252, không mã hoá nổi "✓" hay chữ có dấu:
# print() ném UnicodeEncodeError và cả bộ test sập giữa chừng dù logic đúng.
# Ép stdout sang UTF-8 ngay từ đầu cho khỏi phải dặn người chạy đặt biến môi
# trường PYTHONIOENCODING.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

FAILS: List[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except Exception:
        return True


def trained(vocab: int = 420) -> B.BPETokenizer:
    t = B.BPETokenizer()
    t.train([c[1] for c in B.sample_corpus()], vocab_size=vocab)
    return t


# ==========================================================================


def test_pretokenize() -> None:
    print("\n1. Tiền tách từ")
    p = B.pretokenize("Xin chào, bạn khoẻ không? 42 lần.")
    check("khoảng trắng dính vào từ theo sau", " chào" in p, str(p[:4]))
    check("dấu câu tách riêng", "," in p and "?" in p, str(p))
    check("số tách riêng", " 42" in p, str(p))
    check("giữ nguyên chữ có dấu", " khoẻ" in p, str(p))
    check("ghép lại đúng văn bản gốc",
          "".join(p) == "Xin chào, bạn khoẻ không? 42 lần.")

    check("chuỗi rỗng không sinh mảnh nào", B.pretokenize("") == [])
    check("chỉ khoảng trắng vẫn giữ được", "".join(B.pretokenize("   ")) == "   ")


def test_nfc() -> None:
    print("\n2. Chuẩn hoá NFC (bắt buộc với tiếng Việt)")
    nfc = unicodedata.normalize("NFC", "nghiêng")
    nfd = unicodedata.normalize("NFD", "nghiêng")
    check("NFC và NFD dài khác nhau", len(nfc) != len(nfd), f"{len(nfc)} vs {len(nfd)}")
    check("hai chuỗi KHÔNG bằng nhau khi so trực tiếp", nfc != nfd)
    check("normalize_nfc gộp chúng về một",
          B.normalize_nfc(nfc) == B.normalize_nfc(nfd))

    t = trained()
    check("cùng token sau chuẩn hoá",
          t.encode(nfc) == t.encode(nfd),
          f"{len(t.encode(nfc))} vs {len(t.encode(nfd))}")


def test_bytes_display() -> None:
    print("\n3. Hiển thị byte")
    check(f"khoảng trắng hiện thành {B.SP}", B.bytes_to_display(b" ") == B.SP)
    check("chữ thường hiện bình thường", B.bytes_to_display(b"abc") == "abc")
    check("byte lẻ hiện dạng hex",
          B.bytes_to_display(bytes([0xe1])) == B.raw_byte(0xe1))
    check("chữ có dấu hiện đúng", B.bytes_to_display("ế".encode()) == "ế")
    check(f"xuống dòng hiện thành {B.NL}", B.bytes_to_display(b"\n") == B.NL)

    # Ký hiệu hiển thị bị ràng buộc bởi font chứ không phải thẩm mỹ — xem chú
    # thích trong bpe_core.py. Bài này chốt lại: mọi ký hiệu phải nằm trong bộ
    # mà Consolas / Cascadia Code / Segoe UI đều có glyph.
    safe = set("·¶→‹›«»…■")
    check("ký hiệu hiển thị nằm trong bộ font nào cũng có",
          set(B.SP + B.NL + B.TAB + B.RAW_OPEN + B.RAW_CLOSE) <= safe)


def test_train() -> None:
    print("\n4. Huấn luyện")
    t = trained()
    s = t.stats
    check("có sinh ra luật gộp", len(t.merges) > 50, str(len(t.merges)))
    check("từ điển bắt đầu từ 256 byte",
          all(t.vocab[i] == bytes([i]) for i in range(256)))
    check("cỡ từ điển = 256 + số luật", s.vocab_size == 256 + len(t.merges))
    check("corpus co lại sau huấn luyện", s.tokens_end < s.tokens_start,
          f"{s.tokens_start} → {s.tokens_end}")
    check("tỉ lệ nén > 1", s.compression > 1.5, f"{s.compression:.2f}")

    check("thứ hạng đánh số liên tục từ 0",
          [m.rank for m in t.merges] == list(range(len(t.merges))))
    check("tần suất giảm dần theo thứ hạng (cặp phổ biến gộp trước)",
          all(t.merges[i].freq >= t.merges[i + 1].freq
              for i in range(len(t.merges) - 1)))
    check("số token corpus giảm đơn điệu",
          all(t.merges[i].corpus_tokens >= t.merges[i + 1].corpus_tokens
              for i in range(len(t.merges) - 1)))
    check("mỗi luật giảm token đúng bằng tần suất cặp",
          t.merges[0].corpus_tokens == s.tokens_start - t.merges[0].freq)

    check("token mới = nối trái với phải",
          all(m.piece == m.left + m.right for m in t.merges))
    check("id mới luôn ≥ 256", all(m.new_id >= 256 for m in t.merges))
    check("không có id trùng",
          len({m.new_id for m in t.merges}) == len(t.merges))

    small = B.BPETokenizer()
    small.train([c[1] for c in B.sample_corpus()], vocab_size=300)
    check("vocab nhỏ hơn thì ít luật hơn", len(small.merges) < len(t.merges),
          f"{len(small.merges)} vs {len(t.merges)}")
    check("luật đầu của hai lần huấn luyện giống nhau (tất định)",
          small.merges[0].pair == t.merges[0].pair)


def test_encode_decode() -> None:
    print("\n5. Mã hoá / giải mã")
    t = trained()

    for name, body in B.sample_corpus():
        check(f"round-trip {name}",
              t.decode(t.encode(body)) == B.normalize_nfc(body))

    for s in ["", " ", "a", "Xin chào", "🎉 emoji", "日本語",
              "chuỗi\nnhiều\ndòng", "!@#$%^&*()", "x" * 300]:
        check(f"round-trip {s[:14]!r}",
              t.decode(t.encode(s)) == B.normalize_nfc(s))

    check("chuỗi rỗng cho 0 token", t.encode("") == [])
    check("mã hoá tất định", t.encode("tiếng Việt") == t.encode("tiếng Việt"))
    check("token luôn ít hơn hoặc bằng số byte",
          len(t.encode("Xin chào các bạn")) <= len("Xin chào các bạn".encode()))

    # chưa huấn luyện thì mọi thứ rơi về byte — không bao giờ có <UNK>
    raw = B.BPETokenizer()
    s = "Xin chào"
    check("chưa huấn luyện: mỗi byte là một token",
          len(raw.encode(s)) == len(s.encode("utf-8")))
    check("chưa huấn luyện vẫn giải mã ngược đúng", raw.decode(raw.encode(s)) == s)


def test_trace() -> None:
    print("\n6. Vết gộp (phần để dựng hoạt hình)")
    t = trained()
    ids, steps = t.encode_trace(" nghiêng")

    check("có sinh ra bước gộp", len(steps) > 0, str(len(steps)))
    check("kết quả trace khớp với encode thường",
          ids == t._encode_piece(" nghiêng"))
    check("mỗi bước giảm đúng 1 token",
          all(len(s.tokens_after) == len(s.tokens_before) - 1 for s in steps))
    check("bước sau nối tiếp bước trước",
          all(steps[i].tokens_after == steps[i + 1].tokens_before
              for i in range(len(steps) - 1)))
    check("bước cuối cho ra kết quả cuối", steps[-1].tokens_after == ids)
    check("vị trí gộp luôn hợp lệ",
          all(0 <= s.position < len(s.tokens_before) - 1 for s in steps))

    # tính chất quan trọng: áp theo THỨ HẠNG, không phải trái→phải
    ranks = [s.rank for s in steps]
    check("thứ hạng tăng dần (luật học sớm áp trước)",
          ranks == sorted(ranks), str(ranks))
    positions = [s.position for s in steps]
    check("vị trí KHÔNG tăng dần → không phải quét trái sang phải",
          positions != sorted(positions) or len(set(positions)) == 1,
          str(positions))

    _, none = t.encode_trace("z")
    check("mảnh 1 byte không có bước nào", none == [])


def test_training_data_matters() -> None:
    print("\n7. Chi phí token do DỮ LIỆU HUẤN LUYỆN quyết định")
    en_only = B.BPETokenizer()
    en_only.train([B.SAMPLE_EN], vocab_size=420)
    balanced = B.BPETokenizer()
    balanced.train([B.SAMPLE_VI, B.SAMPLE_EN], vocab_size=420)

    s = "Tiếng Việt có dấu"
    a, b = len(en_only.encode(s)), len(balanced.encode(s))
    check("cùng văn bản, bộ học EN tốn nhiều token hơn hẳn", a > b * 1.8,
          f"EN-only={a}, cân bằng={b}")
    check("cả hai vẫn giải mã ngược đúng",
          en_only.decode(en_only.encode(s)) == balanced.decode(balanced.encode(s)))

    pieces = en_only.token_pieces(en_only.encode(s))
    check("bộ học EN làm dấu tiếng Việt vỡ thành byte trần",
          any(B.RAW_OPEN in p for p in pieces), str(pieces[:6]))
    pieces_b = balanced.token_pieces(balanced.encode(s))
    check("bộ cân bằng giữ được cụm có dấu",
          not any(B.RAW_OPEN in p for p in pieces_b), str(pieces_b))

    vi_en = sum(len(en_only.encode(v)) for v, _ in B.PARALLEL)
    en_en = sum(len(en_only.encode(e)) for _, e in B.PARALLEL)
    vi_bal = sum(len(balanced.encode(v)) for v, _ in B.PARALLEL)
    en_bal = sum(len(balanced.encode(e)) for _, e in B.PARALLEL)
    check("bộ học EN: tiếng Việt đắt hơn tiếng Anh", vi_en > en_en,
          f"{vi_en} vs {en_en}")
    check("bộ cân bằng: khoảng cách đó biến mất",
          (vi_bal / en_bal) < (vi_en / en_en) * 0.6,
          f"{vi_bal/en_bal:.2f} vs {vi_en/en_en:.2f}")


def test_lessons() -> None:
    print("\n8. Các bài học khác")
    t = trained()

    r = B.letter_alignment(t, "strawberry", "r")
    check("strawberry bị cắt thành nhiều token", r["n_tokens"] > 1, str(r["tokens"]))
    check("đếm đúng số 'r' thật", r["true_count"] == 3)
    check("không token nào là một chữ 'r' đứng riêng đủ để đếm",
          sum(r["per_token"]) == r["true_count"])

    a, b = t.encode("token"), t.encode(" token")
    check("'token' và ' token' cho dãy token khác nhau", a != b,
          f"{t.token_pieces(a)} vs {t.token_pieces(b)}")
    check("chữ hoa và chữ thường khác nhau",
          t.encode("Token") != t.encode("token"))

    row = B.measure(t, "VI", "Tiếng Việt")
    check("chữ có dấu tốn nhiều byte hơn số ký tự",
          row.utf8_bytes > row.chars, f"{row.utf8_bytes} byte / {row.chars} ký tự")
    check("bytes_per_char của tiếng Việt > 1", row.bytes_per_char > 1.2,
          f"{row.bytes_per_char:.2f}")
    row_en = B.measure(t, "EN", "Hello world")
    check("tiếng Anh thuần: 1 byte mỗi ký tự", row_en.bytes_per_char == 1.0)


def test_save_load() -> None:
    print("\n9. Lưu và nạp lại")
    import os
    import tempfile

    t = trained()
    path = os.path.join(tempfile.gettempdir(), "bpe_test.json")
    t.save(path)

    t2 = B.BPETokenizer()
    t2.load(path)
    check("số luật giữ nguyên", len(t2.merges) == len(t.merges))
    check("mã hoá ra kết quả y hệt",
          t2.encode("Tiếng Việt có dấu") == t.encode("Tiếng Việt có dấu"))
    check("từ điển khớp nhau",
          all(t2.vocab[i] == t.vocab[i] for i in t.vocab))
    os.remove(path)


def test_viz() -> None:
    print("\n10. Trực quan hoá (dựng ảnh không cần màn hình)")
    import numpy as np
    import bpe_viz as V

    t = trained()
    ids, steps = t.encode_trace(" nghiêng")

    s = V.TokenStrip(660, 250)
    check("dải rỗng vẫn dựng được", s.frame().size == (660, 250))
    s.set_tokens(t.token_pieces(ids), "thử")
    check("dải có nội dung", _nonblank(s.frame()))

    st = steps[0]
    frames = []
    for ph in (0.15, 0.55, 0.90):
        s.set_merge(t.token_pieces(st.tokens_before), st.position, st.result, ph, st.rank)
        frames.append(np.asarray(s.frame().convert("RGB"), np.int32))
    check("ba giai đoạn gộp cho ra ba khung khác nhau",
          int(np.abs(frames[0] - frames[1]).sum()) > 5000
          and int(np.abs(frames[1] - frames[2]).sum()) > 5000)

    # Cả hai khung này có hoạt hình mọc dần. Lùi mốc thời gian về quá khứ để
    # test tất định, thay vì sleep() rồi hy vọng máy đủ nhanh.
    c = V.MergeCurve(600, 250)
    c.set_merges(t.merges)
    c._t0 -= 5.0
    check("đường cong có nội dung", _nonblank(c.frame()))

    b = V.CostBars(600, 220)
    b.set_rows([("a", 22, V.ROSE, ""), ("b", 9, V.TEAL, "")], title="thử")
    check("thanh chi phí bắt đầu từ 0 (có hoạt hình)",
          not _nonblank(b.frame(), thresh=1500))
    b._t0 -= 5.0
    check("thanh chi phí mọc đủ sau khi hoạt hình xong", _nonblank(b.frame()))

    p = V.MergePlayer(s, t)
    p.load(steps, ids)
    check("player nạp đủ bước", len(p.steps) == len(steps))
    p.play()
    p.tick()
    check("player chạy không lỗi", p.playing or not steps)


def _nonblank(img, thresh: int = 700) -> bool:
    import numpy as np
    a = np.asarray(img.convert("RGB"), np.int32)
    return int((np.abs(a - np.array([10, 14, 22])).sum(2) > 40).sum()) > thresh


# ==========================================================================


def main() -> int:
    print("=" * 62)
    print("Tokenizer Lab — self-test")
    print("=" * 62)
    for fn in (test_pretokenize, test_nfc, test_bytes_display, test_train,
               test_encode_decode, test_trace, test_training_data_matters,
               test_lessons, test_save_load, test_viz):
        try:
            fn()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            FAILS.append(f"{fn.__name__}: {exc}")

    print("\n" + "=" * 62)
    if FAILS:
        print(f"THẤT BẠI: {len(FAILS)}")
        for f in FAILS:
            print("  -", f)
        return 1
    print("TẤT CẢ ĐỀU PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
