"""Visual effects applied inside the portal quad (BGR ROI in → BGR ROI out)."""

from __future__ import annotations

import cv2
import numpy as np


def effect_neon_edges(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 140)
    glow = cv2.GaussianBlur(edges, (0, 0), 2.5)
    base = (roi.astype(np.float32) * 0.18).astype(np.uint8)
    neon = np.zeros_like(roi)
    neon[:, :, 0] = glow
    neon[:, :, 1] = (glow.astype(np.float32) * 0.55).astype(np.uint8)
    neon[:, :, 2] = edges
    return cv2.add(base, neon)


def effect_cyberpunk(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    teal = np.array([210, 180, 40], dtype=np.float32)
    magenta = np.array([180, 40, 230], dtype=np.float32)
    mix = gray[..., None]
    out = teal * (1.0 - mix) + magenta * mix
    noise = np.random.randint(0, 18, roi.shape, dtype=np.uint8)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.add(out, noise)


def effect_cartoon(roi: np.ndarray) -> np.ndarray:
    height, width = roi.shape[:2]
    small = cv2.resize(
        roi,
        (max(1, width // 2), max(1, height // 2)),
        interpolation=cv2.INTER_AREA,
    )
    smooth = cv2.bilateralFilter(small, d=7, sigmaColor=60, sigmaSpace=60)
    smooth = cv2.resize(smooth, (width, height), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 5),
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        2,
    )
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(smooth, edges_bgr)


def effect_thermal(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def effect_kaleidoscope(roi: np.ndarray) -> np.ndarray:
    height, width = roi.shape[:2]
    half_h, half_w = height // 2, width // 2
    if half_h < 2 or half_w < 2:
        return roi
    tile = roi[:half_h, :half_w]
    top = np.hstack([tile, cv2.flip(tile, 1)])
    bottom = cv2.flip(top, 0)
    out = np.vstack([top, bottom])
    return cv2.resize(out, (width, height), interpolation=cv2.INTER_LINEAR)


def effect_matrix(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    out = np.zeros_like(roi)
    out[:, :, 1] = gray
    out[:, :, 0] = (gray.astype(np.float32) * 0.15).astype(np.uint8)
    out[::2, :] = (out[::2, :].astype(np.float32) * 0.65).astype(np.uint8)
    return out


def effect_pixelate(roi: np.ndarray) -> np.ndarray:
    height, width = roi.shape[:2]
    block = max(6, min(height, width) // 28)
    small = cv2.resize(
        roi,
        (max(1, width // block), max(1, height // block)),
        interpolation=cv2.INTER_LINEAR,
    )
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def effect_turbo(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def effect_poster(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    out = np.zeros_like(roi)
    out[gray < 60] = (15, 8, 10)
    out[(gray >= 60) & (gray < 130)] = (118, 30, 214)
    out[(gray >= 130) & (gray < 195)] = (35, 140, 235)
    out[gray >= 195] = (235, 240, 240)
    return out


def effect_invert_pop(roi: np.ndarray) -> np.ndarray:
    inverted = cv2.bitwise_not(roi)
    hsv = cv2.cvtColor(inverted, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.45, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


EFFECT_PIPELINE = [
    effect_neon_edges,
    effect_cyberpunk,
    effect_cartoon,
    effect_thermal,
    effect_kaleidoscope,
    effect_matrix,
    effect_pixelate,
    effect_turbo,
    effect_poster,
    effect_invert_pop,
]

EFFECT_LABELS = [
    "neon-edges",
    "cyberpunk",
    "cartoon",
    "thermal",
    "kaleidoscope",
    "matrix",
    "pixelate",
    "turbo",
    "poster",
    "invert-pop",
]
