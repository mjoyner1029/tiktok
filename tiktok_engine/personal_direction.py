"""Reference-led shot selection, separate from cut timing and styling.

The cues estimate composition and motion; they do not identify a scene's meaning.
Only numeric features are kept from the sampled source windows.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from . import personal_style as style
from .personal_edit import EditError, FPS


@dataclass(frozen=True)
class ShotCue:
    scale: float
    energy: float
    light: float
    motion: style.Motion = style.Motion()
    focus: tuple[float, float] = (0.5, 0.5)
    confidence: float = 0.0
    internal_jump: float = 0.0

    @property
    def role(self):
        if self.confidence < 0.12:
            return "unclear framing"
        return (
            "wide composition" if self.scale < 0.32 else
            "tight detail" if self.scale > 0.50 else "subject-led framing"
        )


@lru_cache(maxsize=1)
def _faces():
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return None if detector.empty() else detector


def _internal_jump(images: np.ndarray) -> float:
    """Find a strong, persistent scene break inside a sampled source window."""
    if len(images) < 5:
        return 0.0
    values = images[:, ::3, ::3].astype(np.float32)
    steps = np.abs(np.diff(values, axis=0)).mean(axis=(1, 2))
    threshold = max(21.0, 3.2 * float(np.median(steps)) + 8)
    strength = 0.0
    for i in range(1, len(steps) - 1):
        d = float(steps[i])
        if d < threshold or steps[i-1] + steps[i+1] >= 0.90 * d:
            continue
        persist = float(np.abs(values[i-1] - values[i+2]).mean())
        if persist >= 0.75 * d:
            strength = max(strength, min(1.0, d / 54))
    return strength


def describe(frames: np.ndarray, aspect: float) -> ShotCue:
    """Infer shot scale from framing, with a face-size cue when detectable."""
    n = len(frames)
    proxy = style.gray(frames)
    energy = style.describe(frames).activity
    # Ignore extreme flashes/fades in the framing estimate, but not in rendering.
    usable = [i for i in range(n) if 18 < proxy[i].mean() < 221] or list(range(n))
    evenly = np.linspace(0, len(usable) - 1, min(3, len(usable)), dtype=int)
    y, x = np.mgrid[0:style.H, 0:style.W].astype(np.float32)
    x /= style.W - 1
    y /= style.H - 1
    crops = []
    face_crops = []
    detector = _faces()
    for j in evenly:
        image = proxy[usable[j]]
        edge = np.abs(cv2.Laplacian(cv2.GaussianBlur(image, (3, 3), 0), cv2.CV_32F))
        # Largest edges should not dominate texture (for example a subtitle).
        edge = np.minimum(edge, 24)
        edge[[0, -1], :] = 0
        edge[:, [0, -1]] = 0
        weight = float(edge.sum())
        if weight > 120:
            cx, cy = float((x * edge).sum() / weight), float((y * edge).sum() / weight)
            spread = math.sqrt(float((((x - cx) ** 2 + (y - cy) ** 2) * edge).sum() / weight))
            scale = min(1.0, max(0.0, (0.435 - spread) / 0.37) ** 1.35)
            crops.append((scale, cx, cy, min(0.65, weight / 7000)))
        if detector is not None:
            # Restore the original aspect before running the face classifier.
            fw = max(32, round(192 * min(1.0, aspect)))
            fh = max(32, round(192 * min(1.0, 1 / aspect)))
            img = cv2.resize(image, (fw, fh))
            faces = detector.detectMultiScale(img, scaleFactor=1.15, minNeighbors=5, minSize=(20, 20))
            if len(faces):
                u, v, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                scale = min(1.0, max(0.0, 1.9 * h / fh - 0.05))
                face_crops.append((scale, (u + w / 2) / fw, (v + h / 2) / fh, 0.95))
    if len(face_crops) >= (len(evenly) // 2 + 1):
        scale, cx, cy, confidence = np.median(face_crops, axis=0)
    elif crops:
        scale, cx, cy, confidence = np.median(crops, axis=0)
    else:
        scale, cx, cy, confidence = 0.5, 0.5, 0.5, 0.0
    motion = style.measure_motion(frames[:24])
    return ShotCue(
        float(scale), math.log1p(energy) / 3.7,
        float(np.median([proxy[i].mean() for i in usable]) / 255),
        motion, (float(cx), float(cy)), float(confidence), _internal_jump(proxy),
    )


def _shot_cost(wanted, source):
    motion = 2.0 * (
        abs(wanted.motion.zoom - source.motion.zoom)
        + abs(wanted.motion.x - source.motion.x)
        + abs(wanted.motion.y - source.motion.y)
    )
    scale_weight = 0.65 + min(wanted.confidence, source.confidence)
    if wanted.confidence < 0.12:
        scale_weight = 0.0
    return (
        scale_weight * abs(wanted.scale - source.scale)
        + 0.52 * abs(wanted.energy - source.energy)
        + 0.25 * abs(wanted.light - source.light)
        + motion
        + 0.85 * source.internal_jump
    )


def _cut_cost(a, b, sa, sb, same_source):
    # Match the *change* across the cut, not just two stills independently.
    scale_change = abs((b.scale - a.scale) - (sb.scale - sa.scale))
    if min(a.confidence, b.confidence) < 0.12:
        scale_change = 0.0
    energy_change = abs((b.energy - a.energy) - (sb.energy - sa.energy))
    return 0.50 * scale_change + 0.22 * energy_change + (0.12 if same_source else 0)


def _sample(sources, capacities, boundaries):
    result = []
    for media, capacity, cuts in zip(sources, capacities, boundaries):
        if not capacity:
            result.append([])
            continue
        # Analyze short continuous windows across each clip, not just its opener.
        # Bound the number of decodes even for long phone clips.
        last = max(0, capacity - 22)
        sampled = {round(x) for x in np.linspace(0, last, 6)}
        # Include the starts of newly detected scenes instead of hoping a
        # uniform time sample will land just after the cut.
        if cuts:
            selected = np.linspace(0, len(cuts) - 1, min(10, len(cuts)), dtype=int)
            sampled.update(cuts[i] for i in selected if cuts[i] <= last)
        starts = sorted(sampled)
        windows = []
        for start in starts:
            try:
                frames = style.decode(media.path, start / FPS, min(22, capacity - start))
            except EditError:
                # A bad seek does not invalidate a usable baseline assignment.
                continue
            windows.append((start, describe(frames, media.width / media.height)))
        result.append(windows)
    return result


def choose_shots(reference, sources, capacities, lengths, baseline, *, boundaries=None, lock_scenes=False):
    boundaries = boundaries if boundaries is not None else [[] for _ in sources]
    samples = _sample(sources, capacities, boundaries)

    def crosses(pick, size):
        source, start = pick
        cuts = boundaries[source]
        return bisect_left(cuts, start + size) - bisect_right(cuts, start)
    picks = baseline.copy()
    cues = {}

    def cue(pick, length):
        if (pick, length) not in cues:
            src, start = pick
            # Reuse a proxy only near its sampled time. For a fallback cut far
            # from a sample, inspect that selected range rather than guessing.
            close = min(samples[src], key=lambda row: abs(row[0] - start), default=None)
            if close is not None and close[0] == start and length == 22:
                value = close[1]
            else:
                m = sources[src]
                value = describe(
                    style.decode(m.path, start / FPS, min(length, 36)), m.width / m.height
                )
            cues[pick, length] = value
        return cues[pick, length]

    # Bound proxy decode count: candidates use the same sampled window lengths.
    # Rescore baseline (and final report) with the exact selected clip segment.
    clips = [[(src, start, value) for start, value in rows] for src, rows in enumerate(samples)]
    chosen = [cue(p, n) for p, n in zip(picks, lengths)]
    occupancy = [[] for _ in sources]
    for i, ((src, start), length) in enumerate(zip(picks, lengths)):
        occupancy[src].append((start, start + length, i))
    for spans in occupancy:
        spans.sort()

    def score(i, pick, measured):
        total = _shot_cost(reference[i], measured) + 1.5 * crosses(pick, lengths[i])
        if i:
            total += _cut_cost(reference[i-1], reference[i], chosen[i-1], measured, picks[i-1][0] == pick[0])
        if i + 1 < len(reference):
            total += _cut_cost(reference[i], reference[i+1], measured, chosen[i+1], pick[0] == picks[i+1][0])
        return total

    for order in (range(len(picks)), range(len(picks) - 1, -1, -1)):
        for i in order:
            src, start = picks[i]
            size = lengths[i]
            occupancy[src].remove((start, start + size, i))
            current = score(i, picks[i], chosen[i])
            candidates = []
            for s, windows in enumerate(clips):
                spans = occupancy[s]
                for _, first, approx in windows:
                    if (
                        first + size > capacities[s] or (s, first) == picks[i]
                        or (lock_scenes and crosses((s, first), size))
                    ):
                        continue
                    k = bisect_left(spans, (first,))
                    if (k and spans[k-1][1] > first) or (k < len(spans) and spans[k][0] < first + size):
                        continue
                    candidates.append((score(i, (s, first), approx), s, first))
            # Check the most promising short windows using their real size.
            # Never make a move unless it improves the modeled local sequence.
            best = (current - 0.025, picks[i], chosen[i])
            for _, s, first in sorted(candidates)[:2]:
                try:
                    measured = cue((s, first), size)
                except EditError:
                    continue
                value = score(i, (s, first), measured)
                if value < best[0]:
                    best = value, (s, first), measured
            _, picks[i], chosen[i] = best
            s, first = picks[i]
            k = bisect_left(occupancy[s], (first,))
            occupancy[s].insert(k, (first, first + size, i))

    # At full utilization there may be no unused windows. Equal-duration swaps
    # can improve the sequence without disturbing its frame count or capacity.
    for i in range(len(picks) - 1):
        j = i + 1
        if lengths[i] != lengths[j]:
            continue

        def adjacent_cost():
            return (
                _shot_cost(reference[i], chosen[i]) + _shot_cost(reference[j], chosen[j])
                + sum(
                    _cut_cost(reference[k-1], reference[k], chosen[k-1], chosen[k], picks[k-1][0] == picks[k][0])
                    for k in range(max(1, i), min(len(picks), j + 2))
                )
            )

        before = adjacent_cost()
        picks[i], picks[j] = picks[j], picks[i]
        chosen[i], chosen[j] = chosen[j], chosen[i]
        if adjacent_cost() >= before - 0.025:
            picks[i], picks[j] = picks[j], picks[i]
            chosen[i], chosen[j] = chosen[j], chosen[i]
    return picks


def crop_anchor(wanted, source, source_aspect, output_aspect):
    """Put salient content near the reference position without cropping it out."""
    visible = (min(1.0, output_aspect / source_aspect), min(1.0, source_aspect / output_aspect))
    values = []
    for ref, src, span in zip(wanted.focus, source.focus, visible):
        if span > 0.99 or source.confidence < 0.12:
            values.append(0.5)
            continue
        # Avoid edge placement on uncertain references or rows with no clear subject.
        blend = min(wanted.confidence, 0.85)
        position = 0.5 + (min(0.75, max(0.25, ref)) - 0.5) * blend
        desired = src - position * span
        values.append(min(1.0, max(0.0, desired / (1 - span))))
    return tuple(values)
