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


def effect_glitch(roi: np.ndarray) -> np.ndarray:
    height, width = roi.shape[:2]
    out = roi.copy()
    blue, green, red = cv2.split(out)
    rng = np.random.default_rng((height * 31 + width) % 10_000)
    slice_count = max(4, height // 40)
    y_splits = np.linspace(0, height, slice_count + 1, dtype=int)
    for i in range(slice_count):
        y0, y1 = y_splits[i], y_splits[i + 1]
        if y1 <= y0:
            continue
        shift = int(rng.integers(-width // 12, width // 12 + 1))
        red[y0:y1] = np.roll(red[y0:y1], shift, axis=1)
        blue[y0:y1] = np.roll(blue[y0:y1], -shift // 2, axis=1)
    out = cv2.merge([blue, green, red])
    band = height // 3
    y = (height // 2 + (width % 17)) % max(1, height - band)
    out[y : y + band // 6] = (
        out[y : y + band // 6].astype(np.float32) * 1.25
    ).clip(0, 255).astype(np.uint8)
    return out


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


def effect_rgb_shift(roi: np.ndarray) -> np.ndarray:
    shift = max(4, roi.shape[1] // 80)
    blue, green, red = cv2.split(roi)
    red = np.roll(red, -shift, axis=1)
    blue = np.roll(blue, shift, axis=1)
    out = cv2.merge([blue, green, red])
    out[::3, :] = (out[::3, :].astype(np.float32) * 0.78).astype(np.uint8)
    return out


def effect_oil_paint(roi: np.ndarray) -> np.ndarray:
    height, width = roi.shape[:2]
    small = cv2.resize(
        roi,
        (max(1, width // 2), max(1, height // 2)),
        interpolation=cv2.INTER_AREA,
    )
    paint = cv2.edgePreservingFilter(small, flags=1, sigma_s=40, sigma_r=0.35)
    paint = cv2.resize(paint, (width, height), interpolation=cv2.INTER_LINEAR)
    levels = 8
    paint = (paint // (256 // levels)) * (256 // levels)
    return paint.astype(np.uint8)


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
    effect_glitch,
    effect_kaleidoscope,
    effect_matrix,
    effect_pixelate,
    effect_rgb_shift,
    effect_oil_paint,
    effect_turbo,
    effect_poster,
    effect_invert_pop,
]

EFFECT_LABELS = [
    "neon-edges",
    "cyberpunk",
    "cartoon",
    "thermal",
    "glitch",
    "kaleidoscope",
    "matrix",
    "pixelate",
    "rgb-shift",
    "oil-paint",
    "turbo",
    "poster",
    "invert-pop",
]
