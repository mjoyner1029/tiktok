"""Analyze style sources independently, then alternate short runs of their cues."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise

import cv2
import numpy as np

from . import personal_style as style
from . import personal_flash as flash
from .personal_edit import FPS, MAX_REFERENCE_SEC, MAX_SHOTS, MIN_SHOT_FRAMES, EditError, Media, _reference_shots


@dataclass(frozen=True)
class Beat:
    span: tuple[int, int]
    reference: int
    incoming: style.Transition | None

    @property
    def length(self) -> int:
        return self.span[1] - self.span[0]


@dataclass(frozen=True)
class ReferenceStyle:
    pixels: np.ndarray
    beats: list[Beat]
    flashes: dict[int, float]
    reference_cuts: list[int]
    active_areas: list[tuple[float, float, float, float] | None]


def _blend(tracks: list[list[Beat]]) -> list[Beat]:
    if len(tracks) == 1:
        return tracks[0]
    queues = [deque(track) for track in tracks]
    result = []
    while any(queues):
        for queue in queues:
            elapsed = 0
            for _ in range(6):
                if not queue:
                    break
                beat = queue.popleft()
                # A seam between two different clips is not a transition
                # observed in either reference. Don't synthesize one from it.
                if result and beat.reference != result[-1].reference:
                    beat = replace(beat, incoming=None)
                result.append(beat)
                elapsed += beat.length
                if elapsed >= 2 * FPS:
                    break
    return result


def _active_picture(pixels: np.ndarray):
    """Identify persistent, roughly centered black bars on an exported reference."""
    probe = pixels[np.linspace(0, len(pixels) - 1, min(42, len(pixels)), dtype=int)]
    lit = np.max(probe, axis=3) > 28

    def span(data):
        size = data.shape[1]
        occupancy = np.quantile(data.mean(axis=2), 0.8, axis=0)
        present = np.flatnonzero(occupancy > 0.30)
        if not len(present):
            return 0, size
        first, last = int(present[0]), int(present[-1]) + 1
        # Require persistent bars on both sides, not just a dark subject,
        # and an interior large enough to contain useful video.
        a, b = first, size - last
        if (
            min(a, b) < 0.065 * size
            or abs(a - b) > 0.14 * size
            or last - first < 0.19 * size
            or float(data[:, :first].mean()) > 0.10
            or float(data[:, last:].mean()) > 0.10
        ):
            return 0, size
        return first, last

    top, bottom = span(lit)
    left, right = span(lit[:, top:bottom].transpose(0, 2, 1))
    if (left, top, right, bottom) == (0, 0, style.W, style.H):
        return None
    return (left / style.W, top / style.H, right / style.W, bottom / style.H)


def _crop_pixels(pixels, area):
    if area is None:
        return pixels
    l, t, r, b = area
    cropped = pixels[:, round(t * style.H):round(b * style.H), round(l * style.W):round(r * style.W)]
    return np.stack([cv2.resize(frame, (style.W, style.H)) for frame in cropped])


def analyze(
    refs: list[Media], sensitivity: float, detect_cuts,
) -> ReferenceStyle:
    durations = [round(ref.duration * FPS) for ref in refs]
    if sum(durations) > MAX_REFERENCE_SEC * FPS:
        raise EditError("Keep the total length of all references at 3 minutes or less.")
    tracks = []
    pixels_by_ref = []
    flashes = {}
    cuts = []
    active = []
    offset = 0
    for idx, (ref, frames) in enumerate(zip(refs, durations)):
        try:
            if frames < MIN_SHOT_FRAMES:
                raise EditError("Use at least a quarter second of video.")
            pixels = style.decode(ref.path, 0, frames)
            if len(pixels) < frames - 1:
                raise EditError("The video ended earlier than expected. Use a local MP4 export.")
            # Some valid CFR conversions end one frame shy of the rounded duration.
            if len(pixels) < frames:
                pixels = np.concatenate((pixels, pixels[-1:]))
            area = _active_picture(pixels)
            raw_cuts = (
                detect_cuts(ref.path, sensitivity, active_area=area)
                if area else detect_cuts(ref.path, sensitivity)
            )
            baseline = _reference_shots(ref.duration, raw_cuts)
            pixels = _crop_pixels(pixels, area)
            aspect = ref.width / ref.height
            if area:
                aspect *= (area[2]-area[0]) / (area[3]-area[1])
            events = style.analyze_boundaries(pixels, list(accumulate(baseline[:-1])), aspect=aspect)
            tuned = []
            for event in events:
                if event.kind == "white_flash":
                    candidates = range(max(1, event.frame-event.before), min(len(pixels)-1, event.frame+event.after))
                    peak = max(candidates, key=lambda i: float(pixels[i].mean()), default=None)
                    if peak is not None:
                        event = replace(event, light=flash.measure(pixels, peak, event.strength))
                tuned.append(event)
            events = tuned
            ranges = pairwise([0, *[event.frame for event in events], frames])
            pulses = style.find_flash_pulses(pixels)
            for event in events:
                if event.kind == "white_flash":
                    for i in range(event.frame - event.before, event.frame + event.after):
                        pulses.pop(i, None)
        except EditError as exc:
            raise EditError(f"Reference {idx + 1}: {exc}") from exc
        flashes.update({offset + i: v for i, v in pulses.items()})
        tracks.append([
            Beat((a + offset, b + offset), idx, incoming)
            for (a, b), incoming in zip(ranges, [None, *events])
        ])
        cuts.append(len(events))
        active.append(area)
        pixels_by_ref.append(pixels)
        offset += frames
    if sum(map(len, tracks)) > MAX_SHOTS:
        raise EditError(f"Use at most {MAX_SHOTS} detected shots across your references.")
    pixels = pixels_by_ref[0] if len(refs) == 1 else np.concatenate(pixels_by_ref)
    return ReferenceStyle(pixels, _blend(tracks), flashes, cuts, active)
