"""NumPy ports of selected MIT-licensed FilmCraft render primitives.

Upstream 8a88f5472f02d365dba664c569a45f097b02187f (ArtCraft Team and
the FilmCraft contributors). See third_party/filmcraft for source and terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


_RGB_LMS = np.array(
    [
        [0.41222147, 0.53633255, 0.051445995],
        [0.2119035, 0.6806995, 0.10739696],
        [0.08830246, 0.28171885, 0.6299787],
    ],
    dtype=np.float32,
)
_LMS_LAB = np.array(
    [
        [0.21045426, 0.7936178, -0.004072047],
        [1.9779985, -2.4285922, 0.4505937],
        [0.025904037, 0.78277177, -0.80867577],
    ],
    dtype=np.float32,
)
_LAB_LMS = np.linalg.inv(_LMS_LAB)
_LMS_RGB = np.linalg.inv(_RGB_LMS)


def oklab(rgb):
    """FilmCraft color_match::oklab, batched over nonlinear SDR inputs."""
    return np.cbrt(srgb_to_linear(rgb) @ _RGB_LMS.T) @ _LMS_LAB.T


def _rgb(lab):
    return linear_to_srgb(((lab @ _LAB_LMS.T) ** 3) @ _LMS_RGB.T)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def tonal_weights(lightness):
    """FilmCraft shadow/midtone/highlight masks."""
    shadows = _smoothstep(0.55, 0.15, lightness)
    highlights = _smoothstep(0.45, 0.85, lightness)
    return np.stack(
        (shadows, np.maximum(0, 1 - shadows - highlights), highlights), axis=-1
    )


def skin_weight(lab):
    """FilmCraft's heuristic skin-color guard; this is not face recognition."""
    light, a, b = np.moveaxis(lab, -1, 0)
    c = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a))
    outside = np.maximum.reduce([20 - h, h - 75, np.zeros_like(h)])
    return np.clip(1 - outside / 10, 0, 1) * (
        (c >= 0.02) & (c <= 0.2) & (light >= 0.25) & (light <= 0.92)
    )


def _stats(lab):
    w = tonal_weights(lab[:, 0])
    wc = w * (1 - 0.8 * skin_weight(lab[:, None, :]))
    sw = w.sum(axis=0)
    cs = wc.sum(axis=0)
    return sw / len(lab), np.column_stack(
        (
            (lab[:, 0] @ w) / np.maximum(sw, 1e-6),
            (wc.T @ lab[:, 1:]) / np.maximum(cs[:, None], 1e-6),
        )
    )


@dataclass(frozen=True)
class Grade:
    offsets: np.ndarray
    distance_before: float
    distance_after: float


def _sample(frames):
    selected = frames[
        np.linspace(0, len(frames) - 1, min(len(frames), 12)).round().astype(int),
        4:-4:4,
        4:-4:4,
    ]
    return oklab(selected.reshape(-1, 3).astype(np.float32) / 255)


def _transfer(lab, offsets):
    delta = tonal_weights(lab[..., 0]) @ offsets
    # Protect likely skin-color pixels rather than changing an entire scene
    # to match a reference backdrop with a different palette.
    delta[..., 1:] *= 1 - 0.8 * skin_weight(lab)[..., None]
    return np.clip(_rgb(lab + delta), 0, 1)


def estimate_grade(reference, source, *, strength_limit=1.0) -> Grade | None:
    """Fit modest per-band shifts and only accept an improved color score."""
    ref, src = _sample(reference), _sample(source)
    rw, rt = _stats(ref)
    sw, st = _stats(src)
    overlap = np.minimum(rw, sw)
    metric = np.sqrt(np.minimum(1, 3 * overlap)[:, None]) * np.array([1, 2, 2])
    before = float(np.linalg.norm((st - rt) * metric))
    if before < 0.007:
        return None
    offsets = np.clip(rt - st, [-0.11, -0.055, -0.055], [0.11, 0.055, 0.055])
    offsets *= np.minimum(1, overlap * 6)[:, None]
    skin = skin_weight(src) >= 0.8
    skin_hue = np.degrees(np.arctan2(src[skin, 2], src[skin, 1]))
    best = None
    best_score = before
    for strength in sorted({min(x, strength_limit) for x in (0.25, 0.50, 0.75, 1.0)}):
        candidate = (offsets * strength).astype(np.float32)
        transformed = oklab(_transfer(src, candidate))
        if skin_hue.size >= 8:
            h2 = np.degrees(np.arctan2(transformed[skin, 2], transformed[skin, 1]))
            hue_shift = np.abs((h2 - skin_hue + 180) % 360 - 180)
            if np.quantile(hue_shift, 0.90) > 8:
                continue
        _, graded = _stats(transformed)
        after = float(np.linalg.norm((graded - rt) * metric))
        score = after + 0.018 * float(np.linalg.norm(candidate))
        if score < best_score and after <= before * 0.97:
            best, best_score = Grade(candidate, before, after), score
    return best


def write_grade_lut(grade: Grade, path: Path, size: int = 33) -> None:
    # IRIDAS .cube uses red fastest, then green, then blue.
    ramp = np.linspace(0, 1, size, dtype=np.float32)
    b, g, r = np.meshgrid(ramp, ramp, ramp, indexing="ij")
    grid = np.stack((r, g, b), axis=-1).reshape(-1, 3)
    pixels = _transfer(oklab(grid), grade.offsets)
    with path.open("x", encoding="ascii") as handle:
        handle.write(f"LUT_3D_SIZE {size}\n")
        np.savetxt(handle, pixels, fmt="%.6f")


# Input and output are decoded display RGB. FilmCraft operates on linear
# channels internally, so explicitly decode/encode at the port's boundary.
_LINEAR = srgb_to_linear(np.arange(256, dtype=np.float32) / 255)
_SRGB_BYTES = np.rint(
    linear_to_srgb(np.linspace(0, 1, 65536, dtype=np.float32)) * 255
).astype(np.uint8)


def linear_mix(a, b, alpha):
    v = _LINEAR[a] * (1 - alpha) + _LINEAR[b] * alpha
    return _SRGB_BYTES[np.rint(v * 65535).astype(np.uint16)]


def wipe_mask(width: int, height: int, direction: str, progress: float):
    """FilmCraft legacy::wipe: pixel centers and a 0.004 UV soft edge."""
    if progress <= 0 or progress >= 1:
        return np.full((1, 1, 1), np.clip(progress, 0, 1), dtype=np.float32)
    if direction in {"down", "up"}:
        uv = (np.arange(height, dtype=np.float32)[:, None] + 0.5) / height
    elif direction in {"right", "left"}:
        uv = (np.arange(width, dtype=np.float32)[None, :] + 0.5) / width
    else:
        raise ValueError("Unknown wipe direction.")
    if direction in {"left", "up"}:
        uv = 1 - uv
    return np.clip((progress - uv) / 0.004 + 0.5, 0, 1)[..., None]
