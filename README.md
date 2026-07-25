# 🦴 60 Days · 60 Mini Projects Challenge

> *"Turning recovery time into building time."*

Gãy chân, bó bột 60 ngày — thay vì chờ, mỗi ngày ship **một mini-project**.

**Landing:** mở [`index.html`](./index.html) (theme light/dark, VI/EN, catalog theo ngày).

---

## Progress Tracker

| Day | Project | Tech | Status | Code |
| :---: | :--- | :--- | :---: | :---: |
| 01 | Runner Kit 3D | 3D / agent kits | 🟢 Done | [Release](https://github.com/KhaiTrang1995/agentic-awesome-kits/tree/main/kits/software/runner-kit-3d) · [Note](./src/day-01-runner-kit-3d) |
| 02 | Hand Tracking Portal | Python, OpenCV, MediaPipe | 🟡 WIP | [View](./src/day-02-hand-tracking-portal) |
| 03…60 | — | — | 🔴 Pending | — |

### 🎁 Gifts (không tính day-slot)

| Gift | Tech | Code |
| :--- | :--- | :---: |
| Portal Cam × J.A.R.V.I.S | MediaPipe, Three.js | [View](./gifts/portal-cam-jarvis) |

---

## Ground Rules

* **1 project / day** — mini-project, tool, hoặc module chạy được.
* **Daily commit** — push trước 23:59.
* **Keep moving** — consistency & tốc độ hơn polish.
* **Gifts** — code sẵn / bonus nằm trong `gifts/`, không chiếm `day-XX`.

---

## Project Structure

```text
mini-projects-challenge/
├── index.html                 # Challenge landing UI
├── docs/
│   └── examples/              # Design reference only
├── gifts/                     # Pre-built gifts (not day slots)
│   └── portal-cam-jarvis/
├── src/
│   ├── day-01-runner-kit-3d/
│   ├── day-02-hand-tracking-portal/
│   └── …                      # day-03 → day-60
├── .gitignore                 # untrack/* ignored (local kits only)
├── LICENSE
└── README.md
```

### Naming

Mỗi ngày challenge:

```text
src/day-XX-short-slug/
```

Quà tặng:

```text
gifts/<gift-slug>/
```

### Local only (`untrack/`)

Thư mục `untrack/` chứa **kit / skill cá nhân** dùng khi code với agent — **không** commit, **không** push (đã có trong `.gitignore`).

---

## Quick start (landing)

```bash
# từ root repo
npx --yes serve -l 5500 .
# → http://localhost:5500
```

Gift demo: http://localhost:5500/gifts/portal-cam-jarvis/
