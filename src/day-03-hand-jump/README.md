# Day 03 — Hand Jump

Game nhảy **Tuyết Phi** (Space / click) + **điều khiển bằng tay** (MediaPipe).

> **Vì sao không GLB trên tay?**  
> Render mesh texture bằng Python/OpenCV (không WebGL) dễ mất màu sau simplify,  
> FPS kém, và không bám tay mượt như gift JARVIS (Three.js).  
> Day 03 chuyển sang use-case ổn định: **AI vision điều khiển game**.

## Chơi

```bash
cd src/day-03-hand-jump
npx --yes serve -l 5500 .
# → http://localhost:5500/game/
```

Cấp quyền **camera**.

| Input | Hành động |
| --- | --- |
| **Space** / click / chạm | Nhảy / start / chơi lại |
| **Chụm ngón cái + trỏ** (edge) | Cùng Space — 1 lần mỗi lần chụm |
| Mở 2 ngón ra | Re-arm (chụm lại = nhảy tiếp) |

Preview webcam góc phải có **khung xương tay** (xanh khi đang chụm).

## Layout

```text
day-03-hand-jump/
├── game/
│   ├── index.html
│   ├── game.js            # Tuyết Phi (runner kit)
│   └── hand-control.js    # MediaPipe → onAction (Space)
├── kit/                   # Runner Kit 3D (vendored)
├── archive-glb-attempt/   # thử nghiệm GLB chibi (tham khảo)
└── README.md
```

## Ghi chú

- Game gốc: [runner-kit-3d / ski-side](https://github.com/KhaiTrang1995/agentic-awesome-kits)  
- Hand model dùng Tasks Vision CDN (giống gift)  
- `archive-glb-attempt/` giữ model + code Python cũ nếu sau này làm WebGL texture
