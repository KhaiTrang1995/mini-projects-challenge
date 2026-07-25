# 🎁 Gift — Portal Cam × J.A.R.V.I.S

> **Quà tặng** — code sẵn trước challenge 60 ngày, không tính vào slot day-XX.

- **Xóa nền webcam** (MediaPipe Selfie Segmenter) → bạn đứng trong **không gian ảo** (matrix + hologram).
- **Lõi địa cầu Quantum** từ `javis/` bám **lòng bàn tay** (Three.js).

Bản demo full HUD Javis gốc: mở `javis/index.html`.

## Chạy

```bash
# từ root repo
npx --yes serve -l 5500 .
# → http://localhost:5500/gifts/portal-cam-jarvis/
```

Hoặc:

```bash
cd gifts/portal-cam-jarvis
npx --yes serve -l 5500 .
```

Cấp quyền **camera**. Không dùng `file://`. Hard refresh: `Ctrl+Shift+R`.

## Điều khiển

| Thao tác | Hiệu ứng |
|---|---|
| **Xòe đủ ~5 ngón** (1 tay) | Hiện lõi Javis trên lòng bàn tay |
| **Thêm tay thứ 2** (mở) | Hố đen vỡ (shatter) |
| **2 tay chụm** (ngón cái + trỏ mỗi tay) | Khung **vuông** — mỗi tay 1 góc, kéo để scale |
| Phím **B** | Bật/tắt xóa nền webcam |
| Không xòe đủ ngón | Không hiện lõi |

Xóa nền (Selfie Segmenter) **preload + warmup** lúc boot.

## File chính

- `app.js` — camera + hand + segmenter + composite
- `jarvis-core.js` — lõi 3D (não hạt + địa cầu + rings)
- `javis/` — UI full dashboard gốc (tham chiếu)

## Lag?

Xem **[PERFORMANCE.md](./PERFORMANCE.md)**. Hand + segmenter chạy mỗi N frame; lõi Three tối ưu `quality: "hand"`.
