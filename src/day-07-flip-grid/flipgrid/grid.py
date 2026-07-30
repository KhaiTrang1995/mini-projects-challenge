"""
Lưới ô lật — phần lõi, KHÔNG đụng tới OpenCV hay camera.

Ý tưởng gói gọn trong một câu: màn hình chia thành lưới ô vuông, mỗi ô có hai
mặt. Tay quét qua ô nào thì ô đó lật sang mặt kia.

Lật ở đây là lật QUANH TRỤC DỌC, và mô phỏng bằng đúng một phép co ngang:

    góc  = tiến_độ × π
    bề ngang hiển thị = bề ngang gốc × |cos(góc)|

Lúc tiến độ = 0.5 thì cos = 0, ô mỏng như một sợi chỉ — đúng khoảnh khắc tấm
thẻ quay nghiêng đúng cạnh về phía người xem. Qua mốc đó thì đổi mặt. Không cần
ma trận 3D, không cần perspective, mà mắt vẫn đọc ra là "nó đang lật".

Chỗ dễ làm ẩu: đổi mặt ngay lúc tay chạm. Làm vậy sẽ thấy ô đổi nội dung TRƯỚC
rồi mới co lại — hỏng hẳn ảo giác. Phải đổi đúng lúc bề ngang bằng 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

# Trạng thái nghỉ: không lật, đứng yên ở mặt hiện tại.
IDLE = 1.0

# Cooldown trừ dần bằng phép cộng dồn số thực, nên sau đúng số bước lẽ ra phải
# về 0 thì hay còn sót lại cỡ 1e-17. So với 0.0 thì ô bị khoá thêm oan một
# nhịp — mắt không thấy nhưng test thấy. So với ngưỡng này thì hết.
_EPS = 1e-6


@dataclass
class Tile:
    """Một ô trong lưới."""

    row: int
    col: int
    x: int
    y: int
    w: int
    h: int
    face: int = 0          # mặt đang hiện: 0 = ảnh gốc, 1 = mặt sau
    progress: float = IDLE  # 0→1 khi đang lật; = IDLE khi đứng yên
    delay: float = 0.0     # giây còn phải đợi trước khi bắt đầu lật
    cooldown: float = 0.0  # giây còn lại trước khi cho phép lật tiếp
    hold: float = 0.0      # giây còn nằm ở mặt sau trước khi tự lật về

    @property
    def flipping(self) -> bool:
        return self.progress < IDLE or self.delay > 0.0

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w * 0.5, self.y + self.h * 0.5)

    @property
    def scale_x(self) -> float:
        """Hệ số co ngang, 1.0 khi nằm phẳng và 0.0 khi quay đúng cạnh."""
        if self.delay > 0.0 or self.progress >= IDLE:
            return 1.0
        return abs(math.cos(self.progress * math.pi))


class FlipGrid:
    """
    Máy trạng thái của cả lưới. Đơn vị thời gian là GIÂY, không phải khung hình.

    Dùng giây để tốc độ lật không đổi khi FPS tụt — camera rời rạc lắm, chạy
    theo khung hình thì máy yếu sẽ lật chậm hẳn đi.
    """

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        *,
        cols: int = 34,
        rows: int = 19,
        flip_seconds: float = 0.34,
        cooldown_seconds: float = 0.35,
        wave_seconds: float = 0.10,
        hold_seconds: float = 0.5,
    ):
        self.flip_seconds = max(0.05, float(flip_seconds))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.wave_seconds = max(0.0, float(wave_seconds))
        # Nằm ở mặt sau bao lâu rồi tự lật về. Con số này quyết định vùng đã
        # lật RỘNG tới đâu: giữ lâu thì vệt tay kéo dài thành một mảng lớn,
        # giữ ngắn thì chỉ còn một quầng bám quanh bàn tay. Đặt 0 thì ô nằm lì
        # ở mặt sau, không bao giờ về.
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.tiles: list[Tile] = []
        self.tile_px = 0
        self.reshape(frame_w, frame_h, cols=cols, rows=rows)

    # ------------------------------------------------------------------
    # Dựng lưới
    # ------------------------------------------------------------------

    def reshape_square(self, frame_w: int, frame_h: int, tile_px: int) -> None:
        """
        Chia lưới theo CỠ Ô tính bằng pixel, để ô ra vuông.

        Đặt thẳng `cols`/`rows` thì hình dạng ô phụ thuộc tỉ lệ khung hình:
        20×11 trên khung 1280×720 cho ô 64×65 (tạm ổn), nhưng cùng lưới đó trên
        khung 640×480 lại cho ô 32×44 — dẹt hẳn. Suy ngược từ cỡ ô thì khung
        nào cũng ra ô vuông.

        Số cột/hàng làm tròn về số nguyên gần nhất, nên ô lệch khỏi hình vuông
        tối đa nửa pixel mỗi chiều — mắt không thấy được.
        """
        tile_px = max(6, int(tile_px))
        self.tile_px = tile_px
        cols = max(1, round(frame_w / tile_px))
        rows = max(1, round(frame_h / tile_px))
        self.reshape(frame_w, frame_h, cols=cols, rows=rows)

    def reshape(self, frame_w: int, frame_h: int, *, cols: int, rows: int) -> None:
        """
        Chia lại lưới. Mọi ô về mặt 0.

        Biên ô tính bằng phép chia dồn (x của cột i = i*W//cols) chứ không phải
        nhân bề rộng cố định — làm vậy thì cột cuối và hàng cuối luôn chạm sát
        mép, không để lại vệt hở một hai pixel khi W không chia hết cho cols.
        """
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.cols = max(1, int(cols))
        self.rows = max(1, int(rows))

        self.tiles = []
        for r in range(self.rows):
            y0 = r * self.frame_h // self.rows
            y1 = (r + 1) * self.frame_h // self.rows
            for c in range(self.cols):
                x0 = c * self.frame_w // self.cols
                x1 = (c + 1) * self.frame_w // self.cols
                self.tiles.append(Tile(row=r, col=c, x=x0, y=y0, w=x1 - x0, h=y1 - y0))

    def __iter__(self) -> Iterator[Tile]:
        return iter(self.tiles)

    def __len__(self) -> int:
        return len(self.tiles)

    def tile_at(self, row: int, col: int) -> Tile:
        return self.tiles[row * self.cols + col]

    # ------------------------------------------------------------------
    # Kích hoạt
    # ------------------------------------------------------------------

    def _start_flip(self, tile: Tile, delay: float) -> None:
        tile.progress = 0.0
        tile.delay = max(0.0, delay)
        tile.hold = 0.0
        tile.cooldown = self.cooldown_seconds + tile.delay + self.flip_seconds

    def touch(
        self,
        points: Sequence[tuple[float, float]],
        radius: float,
    ) -> int:
        """
        Quét một nhúm điểm (đầu ngón, tâm bàn tay) lên lưới.

        Ô nào có tâm nằm trong bán kính thì lật, và lật MUỘN dần theo khoảng
        cách — ô ngay dưới ngón tay đi trước, ô ngoài rìa theo sau. Đó là thứ
        biến một mảng ô lật đồng loạt thành một gợn sóng chạy theo bàn tay.

        Trả về số ô vừa được kích hoạt.
        """
        if not points or radius <= 0.0:
            return 0

        radius_sq = radius * radius
        fired = 0
        for tile in self.tiles:
            if tile.cooldown > _EPS or tile.flipping:
                continue
            cx, cy = tile.center
            best_sq = None
            for px, py in points:
                dx = cx - px
                dy = cy - py
                d_sq = dx * dx + dy * dy
                if best_sq is None or d_sq < best_sq:
                    best_sq = d_sq
            if best_sq is None or best_sq > radius_sq:
                continue
            ratio = math.sqrt(best_sq) / radius
            self._start_flip(tile, ratio * self.wave_seconds)
            fired += 1
        return fired

    def reset(self) -> None:
        for tile in self.tiles:
            tile.face = 0
            tile.progress = IDLE
            tile.delay = 0.0
            tile.cooldown = 0.0
            tile.hold = 0.0

    # ------------------------------------------------------------------
    # Bước thời gian
    # ------------------------------------------------------------------

    def update(self, dt: float) -> None:
        """Đẩy toàn lưới tiến `dt` giây."""
        dt = max(0.0, float(dt))
        if dt == 0.0:
            return
        step = dt / self.flip_seconds

        for tile in self.tiles:
            if tile.cooldown > 0.0:
                tile.cooldown = max(0.0, tile.cooldown - dt)
                if tile.cooldown < _EPS:
                    tile.cooldown = 0.0

            if tile.delay > 0.0:
                tile.delay = max(0.0, tile.delay - dt)
                if tile.delay < _EPS:
                    tile.delay = 0.0
                continue

            if tile.progress >= IDLE:
                # Đang nằm ở mặt sau và đếm ngược để tự lật về chỗ cũ.
                if tile.hold > 0.0:
                    tile.hold -= dt
                    if tile.hold <= _EPS:
                        tile.hold = 0.0
                        # Lật về là việc nội bộ, không hỏi cooldown — cooldown
                        # chỉ để chặn TAY kích hoạt lại quá dày.
                        self._start_flip(tile, 0.0)
                continue

            before = tile.progress
            tile.progress = min(IDLE, tile.progress + step)
            # Đổi mặt đúng lúc đi qua mốc 0.5 — chỗ ô mỏng bằng 0.
            if before < 0.5 <= tile.progress:
                tile.face = 1 - tile.face
            # Vừa lật xong: nếu đang ở mặt sau thì hẹn giờ quay về.
            if before < IDLE <= tile.progress and tile.face == 1:
                tile.hold = self.hold_seconds

    # ------------------------------------------------------------------
    # Truy vấn
    # ------------------------------------------------------------------

    @property
    def flipped_count(self) -> int:
        return sum(1 for t in self.tiles if t.face == 1)

    @property
    def busy_count(self) -> int:
        return sum(1 for t in self.tiles if t.flipping)

    def active_tiles(self) -> Iterable[Tile]:
        """Ô cần vẽ khác đi: đang lật, hoặc đang nằm ở mặt sau."""
        for tile in self.tiles:
            if tile.flipping or tile.face == 1:
                yield tile
