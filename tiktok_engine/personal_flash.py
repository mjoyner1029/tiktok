"""Reference-measured, source-only color and spatial falloff for exposure flashes."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Light:
    alpha: np.ndarray  # Coarse matte only; no source or reference image is retained.
    tint: tuple[float, float, float]
    strength: float


def measure(pixels, index, strength):
    if not 0 < index < len(pixels) - 1:
        return None
    a, peak, b = pixels[index - 1:index + 2].astype(np.float32)
    background = ((a + b) * .5) @ np.array([.2126, .7152, .0722])
    peak_luma = peak @ np.array([.2126, .7152, .0722])
    rise = peak_luma - background
    affected = rise >= max(25, float(np.quantile(rise, .58)))
    tint = np.quantile(peak[affected], .83, axis=0) if np.count_nonzero(affected) > 12 else np.full(3, 245)
    tint = np.clip(tint, 180, 255)
    matte = np.clip(rise / np.maximum(56, (tint @ np.array([.2126, .7152, .0722])) - background), 0, .95)
    # At this resolution the mask carries only the large sweep/falloff;
    # neither recognizable scene detail nor text can be transferred.
    matte = cv2.resize(matte.astype(np.float32), (8, 5), interpolation=cv2.INTER_AREA)
    return Light(matte, tuple(float(channel) for channel in tint), strength)


def render(image, light, level=1.0):
    h, w = image.shape[:2]
    mix = cv2.resize(light.alpha, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] * level
    return np.clip(np.rint(image + mix * (np.array(light.tint, np.float32) - image)), 0, 255).astype(np.uint8)
