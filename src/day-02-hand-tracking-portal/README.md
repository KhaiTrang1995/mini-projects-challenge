# Day 02 — Hand Tracking Portal

OpenCV + MediaPipe (Python): two hands form a **portal square**; effects paint **inside** the quad only.

## Layout

```text
day-02-hand-tracking-portal/
├── main.py
├── portal/
│   ├── __init__.py
│   ├── effects.py         # EFFECT_PIPELINE / EFFECT_LABELS
│   ├── hand_math.py       # landmarks, pinch, corners
│   ├── hand_tracker.py    # MediaPipe Tasks wrapper
│   └── portal_draw.py     # draw_portal, DualPinchCycler, flash
├── examples/
│   └── goku_cube.example.py
├── models/                # hand_landmarker.task (auto-download)
├── requirements.txt
└── README.md
```

## Naming map

| Old | New |
| --- | --- |
| `filters.py` | `effects.py` |
| `FILTERS` / `FILTER_NAMES` | `EFFECT_PIPELINE` / `EFFECT_LABELS` |
| `filter_*` | `effect_*` |
| `landmarks.py` | `hand_math.py` |
| `lm_xy` / `is_pinch` | `landmark_to_pixel` / `is_pinching` |
| `four_corners_from_hands` | `portal_corners_from_hands` |
| `PointSmoother` | `CornerSmoother` |
| `hand_landmarker.py` | `hand_tracker.py` |
| `HandTracker` / `HandLandmarks` | `PalmCameraTracker` / `HandPose` |
| `HAND_CONNECTIONS` | `SKELETON_EDGES` |
| `geometry.py` | `portal_draw.py` |
| `DualPinchCycleDetector` | `DualPinchCycler` |
| `FilterTransition` | `TransitionFlash` |
| `render_portal` | `draw_portal` |

## Setup

```bash
cd src/day-02-hand-tracking-portal
pip install -r requirements.txt
python main.py
```

First run auto-downloads `models/hand_landmarker.task`.

## Controls

| Gesture / key | Effect |
| --- | --- |
| **2 hands** tips form square | Portal + effect inside |
| **Pinch BOTH** (thumb+index) | Next effect + flash |
| `n` / `p` | Next / previous effect |
| `d` | Toggle skeleton debug |
| `q` | Quit |
