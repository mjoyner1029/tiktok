"""Selected Apache-2.0 HyperFrames algorithms ported to NumPy.

Adapted from HeyGen HyperFrames (Copyright 2026 HeyGen, Inc.),
f1670404f02f508c6120d857bc8d0a2b959a3ec8:
packages/core/src/colorGradingCurves.ts (shape-preserving Hermite slopes)
and packages/shader-transitions/src/shaders/registry.ts (sdf-iris mask).
The Python adapters, evidence detector, aspect normalization and tests are
new here. See third_party/hyperframes/LICENSE and README.md.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def _endpoint_slope(first_span, second_span, first_slope, second_slope):
    slope = ((2 * first_span + second_span) * first_slope
             - first_span * second_slope) / (first_span + second_span)
    if np.sign(slope) != np.sign(first_slope):
        return 0.0
    if np.sign(first_slope) != np.sign(second_slope) and abs(slope) > 3 * abs(first_slope):
        return 3 * first_slope
    return slope


def compile_curve(points, outputs, size=1024):
    """Port HyperFrames' shape-preserving cubic color-curve LUT."""
    x, y = np.asarray(points, dtype=float), np.asarray(outputs, dtype=float)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 2 or not isinstance(size, int)
            or size < 2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or x[0] != 0 or x[-1] != 1 or np.any(np.diff(x) <= 0)
            or np.any((y < 0) | (y > 1))):
        raise ValueError("A color curve requires increasing finite unit-interval knots including 0 and 1.")
    spans = np.diff(x)
    slopes = np.diff(y) / spans
    tangents = np.empty_like(x)
    if len(x) == 2:
        tangents[:] = slopes[0]
    else:
        tangents[0] = _endpoint_slope(spans[0], spans[1], slopes[0], slopes[1])
        tangents[-1] = _endpoint_slope(spans[-1], spans[-2], slopes[-1], slopes[-2])
        for i in range(1, len(x)-1):
            before, after = slopes[i-1:i+1]
            if before == 0 or after == 0 or np.sign(before) != np.sign(after):
                tangents[i] = 0
            else:
                w1, w2 = 2*spans[i]+spans[i-1], spans[i]+2*spans[i-1]
                tangents[i] = (w1+w2)/(w1/before+w2/after)
    inputs = np.linspace(0, 1, size)
    segment = np.minimum(np.searchsorted(x, inputs, side="right")-1, len(x)-2)
    a, b = segment, segment+1
    span = x[b]-x[a]
    t = (inputs-x[a])/span
    t2, t3 = t*t, t*t*t
    result = ((2*t3-3*t2+1)*y[a] + (t3-2*t2+t)*span*tangents[a]
              + (-2*t3+3*t2)*y[b] + (t3-t2)*span*tangents[b])
    return np.clip(result, 0, 1)


@lru_cache(maxsize=12)
def _radius(width, height, aspect):
    """Pixel-center signed-distance basis; preserve a circle in display space."""
    if width < 2 or height < 2 or not 0 < aspect < 100:
        raise ValueError("Invalid iris canvas.")
    x = (np.arange(width, dtype=np.float32)+.5)/width-.5
    y = (np.arange(height, dtype=np.float32)+.5)/height-.5
    radius = np.hypot(x[None, :]*aspect, y[:, None])
    return radius / np.hypot(aspect*.5, .5)


def iris_mask(width, height, progress, direction="open", *, aspect=None):
    """Soft SDF iris. A closes into B from the edges or B opens from center.

    HyperFrames' SDF shader uses smoothstep around a radial frontier. Here the
    radius is normalized to the actual canvas corner, fixing aspect-dependent
    incomplete endpoint coverage. No synthetic glow or reference pixels.
    """
    if direction not in {"open", "close"} or not np.isfinite(progress):
        raise ValueError("Invalid iris direction or progress.")
    if progress <= 0:
        return np.zeros((height, width), np.float32)
    if progress >= 1:
        return np.ones((height, width), np.float32)
    radius = _radius(width, height, float(aspect if aspect is not None else width/height))
    # Feather half-width is relative to dimensions, never a hard aliasing edge.
    feather = max(.006, 1.0 / min(width, height))
    edge = progress if direction == "open" else 1-progress
    t = np.clip((edge+feather-radius)/(2*feather), 0, 1)
    inside = t*t*(3-2*t)
    return inside if direction == "open" else 1-inside


@lru_cache(maxsize=12)
def _radius_order(width, height, aspect):
    # Sort once per analysis canvas. Only valid radial thresholds are allowed:
    # points at the same radius must enter together.
    rr = _radius(width, height, aspect).ravel()
    order = np.argsort(rr)
    sorted_radius = rr[order]
    ends = np.flatnonzero(np.r_[np.diff(sorted_radius)>1e-6, True])+1
    return order, ends


def iris_fit(frames, start, stop, aspect):
    """New conservative detector: fit a monotone radial boundary, not a fade.

    Uses five intermediate observations and compares a two-image spatial fit
    with the best global dissolve. Accept only when both scenes are visible
    during the transition, radius progresses, and spatial fit dominates.
    """
    samples = frames[np.linspace(start, stop, 7).round().astype(int), ::4, ::4].astype(np.float32)
    a, b = samples[0], samples[-1]
    delta = b-a
    separation = float(np.mean(np.abs(delta)))
    if separation < 23:
        return 0.0, ""
    middle = samples[1:-1]
    alpha = np.clip(np.sum((middle-a)*delta, axis=(1,2))/np.sum(delta*delta), 0, 1)
    blend_error = float(np.mean(np.abs(middle-(a+alpha[:,None,None]*delta))))
    if blend_error < separation*.19:
        return 0.0, ""
    order, ends = _radius_order(a.shape[1], a.shape[0], float(aspect))
    da = np.abs(middle-a).reshape(5,-1)
    db = np.abs(middle-b).reshape(5,-1)
    best = (0.0, "")
    for direction in ("open", "close"):
        # For opening B occupies the inside; for closing B occupies the outside.
        inside, outside = (db, da) if direction=="open" else (da, db)
        costs = np.cumsum((inside-outside)[:,order], axis=1)[:,ends-1]
        index = np.argmin(costs, axis=1)
        inside_fraction = ends[index]/a.size
        coverage = inside_fraction if direction=="open" else 1-inside_fraction
        loss = float(np.mean(outside.sum(axis=1)+costs[np.arange(5),index])/a.size)
        if (np.all(np.diff(coverage) >= .045) and .018 < coverage[0] < .45
                and .55 < coverage[-1] < .982 and loss < separation*.16
                and loss < blend_error*.57):
            score = 1-loss/separation
            if score>best[0]:
                best=(score,direction)
    return best
