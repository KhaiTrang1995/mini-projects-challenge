# 🦴 60 Days · 60 Mini Projects Challenge

> *"Turning recovery time into building time."*  
> *"Biến thời gian hồi phục thành thời gian build."*

| 🇻🇳 Tiếng Việt | 🇬🇧 English |
| --- | --- |
| Gãy chân, bó bột **60 ngày** — mỗi ngày ship **một mini-project**. | Broken leg, **60 days** in a cast — ship **one mini-project** every day. |
| Landing: [`index.html`](./index.html) (light/dark, VI/EN). | Landing: [`index.html`](./index.html) (light/dark, VI/EN). |

---

## Demo videos · Video demo

| Day | Project | Demo |
| :---: | :--- | :--- |
| 01 | Runner Kit 3D | [TikTok](https://www.tiktok.com/@techspherexai/video/7666047252661652756) |
| 02 | Hand Tracking Portal | [TikTok](https://www.tiktok.com/@techspherexai/video/7666427357254716692) |
| 03 | Hand Jump · Tuyết Phi | [Play in browser](./src/day-03-hand-jump/game/) |

Also listed on the landing page → **#demos**.

---

## Progress Tracker · Theo dõi tiến độ

| Day | Project | Tech | Status | Code / Demo |
| :---: | :--- | :--- | :---: | :--- |
| 01 | Runner Kit 3D | 3D / agent kits | 🟢 Done | [Release](https://github.com/KhaiTrang1995/agentic-awesome-kits/tree/main/kits/software/runner-kit-3d) · [TikTok](https://www.tiktok.com/@techspherexai/video/7666047252661652756) |
| 02 | Hand Tracking Portal | Python, OpenCV, MediaPipe | 🟢 Done | [Code](./src/day-02-hand-tracking-portal) · [TikTok](https://www.tiktok.com/@techspherexai/video/7666427357254716692) |
| 03 | Hand Jump · Tuyết Phi | JS, Three.js, MediaPipe | 🟢 Done | [Play](./src/day-03-hand-jump/game/) |
| 04 | ScanDoc · OCR quét tài liệu | Python, RapidOCR, CustomTkinter | 🟢 Done | [Code](./src/day-04-ocr-scandoc) |
| 05 | RAG Lab · naive RAG để học | Python, NumPy, CustomTkinter | 🟢 Done | [Code](./src/day-05-rag-lab) |
| 06 | Tokenizer Lab · BPE từng bước | Python, Pillow, CustomTkinter | 🟢 Done | [Code](./src/day-06-tokenizer-lab) |
| 07 | Flip Grid · tay quét, ô lật | Python, OpenCV, MediaPipe | 🟢 Done | [Code](./src/day-07-flip-grid) |
| 08…60 | — | — | 🔴 Pending | — |

### 🎁 Gifts · Quà tặng (không tính day-slot / not a day slot)

| Gift | Tech | Code |
| :--- | :--- | :---: |
| Portal Cam × J.A.R.V.I.S | MediaPipe, Three.js | [View](./gifts/portal-cam-jarvis) |

---

## Ground Rules · Luật chơi

| # | 🇻🇳 | 🇬🇧 |
| --- | --- | --- |
| 01 | **1 project / ngày** — mini-project chạy được | **1 project / day** — a working mini-project |
| 02 | **Commit hằng ngày** — push trước 23:59 | **Daily commit** — push before 23:59 |
| 03 | **Tiến lên** — consistency & tốc độ hơn polish | **Keep moving** — consistency over polish |
| 04 | **Gifts** trong `gifts/` — không chiếm `day-XX` | **Gifts** under `gifts/` — not day slots |

---

## Project Structure · Cấu trúc

```text
mini-projects-challenge/
├── index.html                 # landing (VI/EN)
├── docs/examples/             # design refs only
├── gifts/                     # pre-built gifts
│   └── portal-cam-jarvis/
├── src/
│   ├── day-01-runner-kit-3d/
│   ├── day-02-hand-tracking-portal/
│   ├── day-03-hand-jump/
│   ├── day-04-ocr-scandoc/
│   ├── day-05-rag-lab/
│   ├── day-06-tokenizer-lab/
│   ├── day-07-flip-grid/
│   └── …                      # day-08 → day-60
├── .gitignore
├── LICENSE
└── README.md
```

### Naming · Đặt tên

```text
src/day-XX-short-slug/     # challenge days
gifts/<gift-slug>/         # gifts
```

### Local only (`untrack/`)

| 🇻🇳 | 🇬🇧 |
| --- | --- |
| Kit / skill cá nhân — **không** commit, **không** push (đã `.gitignore`). | Personal kits/skills — **do not** commit or push (in `.gitignore`). |

---

## Quick start · Chạy nhanh

```bash
# from repo root
npx --yes serve -l 5500 .
# → http://localhost:5500
```

| Link | URL |
| --- | --- |
| Landing | http://localhost:5500/ |
| Day 03 game | http://localhost:5500/src/day-03-hand-jump/game/ |
| Gift JARVIS | http://localhost:5500/gifts/portal-cam-jarvis/ |

---

## Social

- TikTok: [@techspherexai](https://www.tiktok.com/@techspherexai)
