# Rubix Portal Cam — Performance & visual

## Mục tiêu

- **Look**: mảnh video **vỡ ra** từ tay (push + spin + scale + hố đen radial + viền sáng).
- **FPS**: nhắm **~120** trên màn **≥120Hz** (i7-13700H ổn nếu không bật shadowBlur).

## Vì sao lag trước đây

1. MediaPipe `detectForVideo` **mỗi frame** (nặng hơn canvas).
2. Hàng trăm `drawImage` tile + **`shadowBlur`** (rất đắt trên 2D canvas).
3. Camera 1280×720 + 2 model (hand+face) cùng lúc (bản zip gốc).

## Cách tối ưu hiện tại (`app.js`)

| Kỹ thuật | Chi tiết |
|---|---|
| Throttle ML | `detectEveryN` = 3–4 (render vẫn full `requestAnimationFrame`) |
| Mirror 1 lần | Offscreen canvas mirror → tile sample tọa độ display |
| Không `shadowBlur` | Fake shadow bằng `fillRect` tối lệch |
| Cap tile | `maxTiles` 72–120 |
| Res camera | 960×540 (shatter) / 848×480 (turbo) |
| Void radial | 1 gradient/tâm tay thay vì fill đen từng ô |

## Preset

Trong `app.js`:

```js
const PERF_MODE = "shatter"; // hoặc "turbo"
```

| Mode | Khi nào dùng |
|---|---|
| **`shatter`** (default) | Đẹp, vỡ mạnh, aim 120 FPS |
| **`turbo`** | Còn thấp FPS → thưa tile, 1 tay |

## Lên 120 FPS thật

1. Màn hình / Windows refresh **≥120Hz**.
2. Chrome → tắt battery saver; cắm nguồn laptop.
3. Hard refresh: `Ctrl+Shift+R` tại `http://localhost:5500`.
4. Xem nhãn FPS góc màn: xanh lá ≥100.
5. Nếu dính ~60: màn/OS đang lock 60Hz — rAF không vượt refresh rate.
6. Vẫn lag khi **bật vỡ**: đổi `PERF_MODE = "turbo"`.

## Chạy local

```bash
cd docs/rubix
npx --yes serve -l 5500 .
```

Mở `http://localhost:5500` — xòe tay để bật/tắt hiệu ứng.
