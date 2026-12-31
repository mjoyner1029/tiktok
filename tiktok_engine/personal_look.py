"""Shot-level SDR print-look matching using robust tone and chroma statistics."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import personal_filmcraft as film
from .personal_hyperframes import compile_curve

_P = (5, 20, 50, 80, 95)


@dataclass(frozen=True)
class Look:
    points: np.ndarray
    output: np.ndarray
    tint: np.ndarray
    saturation: np.ndarray
    before: float
    after: float
    curve: str = "linear"


def visible_pixels(pixels, source_aspect, output_aspect, anchor):
    """Analyze the part of the source the fill crop will actually show."""
    h, w = pixels.shape[1:3]
    cw = max(8, min(w, round(w * min(1.0, output_aspect/source_aspect))))
    ch = max(8, min(h, round(h * min(1.0, source_aspect/output_aspect))))
    x, y = round((w-cw) * anchor[0]), round((h-ch) * anchor[1])
    return pixels[:, y:y+ch, x:x+cw]


def stable_reference_pixels(pixels, start, stop, flashes, incoming=0, outgoing=0):
    """Exclude transient edit boundaries from the underlying persistent look.

    If a very short beat has insufficient stable frames, fall back to the
    existing non-flash frames rather than estimating a grade from nothing.
    """
    quiet = [i for i in range(start, stop) if i not in flashes]
    stable = [i for i in quiet if start+incoming <= i < stop-outgoing]
    return pixels[stable if len(stable)>=4 else quiet] if quiet else pixels[start:stop]


def sample(frames):
    indices = np.linspace(0, len(frames)-1, min(len(frames), 12)).round().astype(int)
    pix = frames[indices, 2:-2:3, 2:-2:3].reshape(-1, 3).astype(np.float32) / 255
    return film.oklab(pix)


def _palette(lab):
    l, a, b = np.moveaxis(lab, -1, 0)
    chroma = np.hypot(a, b)
    # Match the cast across tonal ranges, not the dominant color of whatever
    # jacket, wall, or sneaker happened to occupy a shot.
    skin = film.skin_weight(lab)
    w = film.tonal_weights(l) * (1 - .86 * skin[:, None])
    near_neutral = w * np.clip((.16 - chroma[:, None]) / .12, .04, 1.0)
    cast = (near_neutral.T @ lab[:, 1:]) / np.maximum(near_neutral.sum(axis=0)[:, None], 1e-4)
    saturation = (w.T @ np.minimum(chroma, .26)) / np.maximum(w.sum(axis=0), 1e-4)
    return cast, saturation


def _features(lab):
    tint, sat = _palette(lab)
    return np.r_[np.percentile(lab[:, 0], _P), tint.ravel() * .82, sat * .44]


def distance(reference, result):
    return float(np.linalg.norm(_features(sample(reference)) - _features(sample(result))))


def transfer(lab, look):
    toned = lab.copy()
    l = toned[..., 0]
    if look.curve == "hyperframes_cubic":
        table = compile_curve(look.points, look.output)
        l[:] = np.interp(l, np.linspace(0, 1, len(table)), table)
    else:
        l[:] = np.interp(l, look.points, look.output)
    weight = film.tonal_weights(l)
    protect = 1 - .90 * film.skin_weight(lab)[..., None]
    toned[..., 1:] += protect * (toned[..., 1:] * ((weight @ look.saturation)[..., None] - 1) +
                                 weight @ look.tint)
    return np.clip(film._rgb(toned), 0, 1)


def fit(reference, source, *, strength_limit=1.0):
    ref, src = sample(reference), sample(source)
    if not len(ref) or not len(src):
        return None
    p = np.percentile(src[:, 0], _P)
    q = np.percentile(ref[:, 0], _P)
    # A near-flat source can't be stretched into meaningful highlight detail.
    if p[-1] - p[0] < .035:
        return None
    l = np.r_[0.0, p, 1.0]
    delta = np.r_[0.0, np.clip(q-p, -.145, .145), 0.0]
    # Avoid discontinuous knots on a source that contains a large flat area.
    keep = np.r_[True, np.diff(l) > 1e-4]
    points, delta = l[keep], delta[keep]
    if points[-1] < 1:
        points = np.r_[points, 1.]
        delta = np.r_[delta, 0.]
    tint_ref, sat_ref = _palette(ref)
    tint_src, sat_src = _palette(src)
    tint = np.clip(tint_ref - tint_src, -.035, .035)
    sat = np.clip(sat_ref / np.maximum(sat_src, .03), .76, 1.24)
    target = _features(ref)
    before = float(np.linalg.norm(_features(src)-target))
    skin = film.skin_weight(src) >= .8
    h0 = np.arctan2(src[skin, 2], src[skin, 1])
    best = None
    for strength in sorted({min(x, strength_limit) for x in (.40, .68, .90, 1.0)}):
        for chroma in sorted({min(x, strength_limit) for x in (.55, 1.0)}):
            y = np.maximum.accumulate(np.clip(points + strength*delta, 0, 1))
            for curve in ("linear", "hyperframes_cubic"):
                look = Look(points, y, tint*chroma, 1+(sat-1)*chroma, before, before, curve)
                transferred = transfer(src, look)
                result = film.oklab(transferred)
                if h0.size >= 8:
                    h1 = np.arctan2(result[skin, 2], result[skin, 1])
                    shift = np.abs((h1-h0+np.pi) % (2*np.pi)-np.pi)
                    if np.quantile(shift, .90) > np.deg2rad(8):
                        continue
                after = float(np.linalg.norm(_features(result)-target))
                if after < .95*before and (best is None or after < best.after):
                    best = Look(look.points, look.output, look.tint, look.saturation, before, after, curve)
    return best


def write_lut(look, path, size=33):
    ramp = np.linspace(0, 1, size, dtype=np.float32)
    b, g, r = np.meshgrid(ramp, ramp, ramp, indexing="ij")
    grid = np.stack((r, g, b), axis=-1).reshape(-1,3)
    data = transfer(film.oklab(grid), look)
    with path.open("x", encoding="ascii") as handle:
        handle.write(f"LUT_3D_SIZE {size}\n")
        np.savetxt(handle, data, fmt="%.6f")
