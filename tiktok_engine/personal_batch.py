"""Screen a large source library before expensive scene planning.

The score is a lightweight technical-quality heuristic, not a semantic or
cinematic judgement. Every decodable, usable source is considered. Keep the
original upload numbers so the edit report continues to identify its inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    index: int
    frames: int
    quality: float


def quality_score(frames: np.ndarray) -> float:
    if not len(frames):
        raise ValueError("No frames to screen")
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    sharpness = np.median([cv2.Laplacian(g, cv2.CV_32F).var() for g in gray])
    pixels = np.asarray(gray)
    dark = float((pixels < 7).mean())
    bright = float((pixels > 250).mean())
    middle = float(np.median(pixels))
    return float(np.log1p(sharpness) - 2 * dark - 3 * bright - abs(middle - 127) / 165)


def choose_pool(candidates: list[Candidate], count: int, required_frames: int,
                required_longest: int = 0) -> list[int]:
    """Balance input-order coverage and technical quality, then meet capacity.

    A 24-clip preference is not a hard limit. Expand the pool if the requested
    edit needs more unique footage or a longer continuous shot.
    """
    if count < 1 or required_frames < 0 or required_longest < 0:
        raise ValueError("Invalid source selection bounds")
    if len({c.index for c in candidates}) != len(candidates):
        raise ValueError("Duplicate source index")
    if any(c.frames <= 0 or not math.isfinite(c.quality) for c in candidates):
        raise ValueError("Invalid source candidate")
    ordered = sorted(candidates, key=lambda c: c.index)
    count = min(count, len(ordered))
    if not count:
        return []
    chosen: dict[int, Candidate] = {}
    for i in range(count):
        group = ordered[i * len(ordered) // count:(i + 1) * len(ordered) // count]
        best = max(group, key=lambda c: (c.quality, c.frames, -c.index))
        chosen[best.index] = best
    for candidate in sorted(ordered, key=lambda c: (-c.frames, -c.quality, c.index)):
        if (sum(c.frames for c in chosen.values()) >= required_frames
                and max(c.frames for c in chosen.values()) >= required_longest):
            break
        chosen[candidate.index] = candidate
    return sorted(chosen)
