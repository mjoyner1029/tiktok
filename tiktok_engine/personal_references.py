"""Analyze style sources independently, then alternate short runs of their cues."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise

import numpy as np

from . import personal_style as style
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
            baseline = _reference_shots(ref.duration, detect_cuts(ref.path, sensitivity))
            events = style.analyze_boundaries(pixels, list(accumulate(baseline[:-1])))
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
        pixels_by_ref.append(pixels)
        offset += frames
    if sum(map(len, tracks)) > MAX_SHOTS:
        raise EditError(f"Use at most {MAX_SHOTS} detected shots across your references.")
    pixels = pixels_by_ref[0] if len(refs) == 1 else np.concatenate(pixels_by_ref)
    return ReferenceStyle(pixels, _blend(tracks), flashes, cuts)
