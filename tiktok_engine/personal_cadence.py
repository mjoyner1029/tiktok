"""Condense reference rhythm without dropping the edits that give it character."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median


@dataclass(frozen=True)
class Emphasis:
    shot: float = 0.0
    join: float = 0.0


# A plain hard cut shouldn't be "upgraded" to an effect just to look edited.
_TRANSITIONS = {
    "white_flash": 1.35,
    "whip_blur": 1.15,
    "cross_zoom": 1.3,
    "directional_wipe": 1.25,
    "radial_iris": 1.25,
    "dissolve": 1.10,
    "dip_to_black": 1.10,
}


def measure_emphasis(beats, flashes, cues) -> list[Emphasis]:
    hold = max(1, median(beat.length for beat in beats))
    weights = []
    for i, beat in enumerate(beats):
        start, stop = beat.span
        pulses = [strength for frame, strength in flashes.items() if start <= frame < stop]
        duration_weight = 0.20 * min(2.0, max(0.0, math.log2(beat.length / hold)))
        pulse_weight = 0.32 + max(pulses) * 0.70 if pulses else 0.0
        join = (
            _TRANSITIONS.get(beat.incoming.kind, 0.0)
            if i and beat.incoming and beats[i - 1].reference == beat.reference
            else 0.0
        )
        other = cues[i - 1] if i and beats[i-1].reference == beat.reference else None
        framing = (
            min(0.25, max(0.0, abs(cues[i].scale - other.scale) - 0.2))
            if other is not None and min(other.confidence, cues[i].confidence) >= 0.12
            else 0.0
        )
        weights.append(Emphasis(duration_weight + pulse_weight + framing + join * 0.30, join))
    return weights


def sample(count: int, weights: list[Emphasis]) -> list[int]:
    """Choose ordered beats near the original cadence, favoring observed accents.

    Keep the opening and ending for edits with at least two slots. A transition
    earns its full reward only if the plan keeps both sides together. Dynamic
    programming is O(shots × slots) using a prefix max and a separate adjacency
    check; it does not try every possible sequence.
    """
    n = len(weights)
    if count <= 1:
        return [0]
    if count >= n:
        return list(range(n))
    gap = (n - 1) / (count - 1)
    unreachable = -math.inf
    previous = [weights[0].shot] + [unreachable] * (n - 1)
    back = [[-1] * n]
    for slot in range(1, count):
        current = [unreachable] * n
        parents = [-1] * n
        best, best_index = unreachable, -1
        first = n - 1 if slot == count - 1 else slot
        last = n - count + slot
        for i in range(1, last + 1):
            if previous[i - 1] > best:
                best, best_index = previous[i - 1], i - 1
            if i < first:
                continue
            joined = previous[i - 1] + weights[i].join
            score, parent = (joined, i - 1) if joined > best else (best, best_index)
            # A shot may trade places with a nearby beat, not jump to a
            # disconnected part of the reference just because it has an effect.
            displacement = (i - slot * gap) / gap
            current[i] = score + weights[i].shot - 1.4 * displacement**2
            parents[i] = parent
        back.append(parents)
        previous = current
    result = [n - 1]
    for row in reversed(back[1:]):
        result.append(row[result[-1]])
    return result[::-1]


def selection_cost(indices, slot, candidate, weights):
    """Prefer not to break an accented pair to fill a missing reference."""
    old = indices[slot]
    indexed = set(indices)
    disruption = weights[old].shot
    if old - 1 in indexed:
        disruption += weights[old].join
    if old + 1 in indexed:
        disruption += weights[old + 1].join
    if slot in (0, len(indices) - 1):
        disruption += 0.75
    incoming = weights[candidate].shot
    if candidate - 1 in indexed and candidate - 1 != old:
        incoming += weights[candidate].join
    if candidate + 1 in indexed and candidate + 1 != old:
        incoming += weights[candidate + 1].join
    return abs(old - candidate) + 1.5 * (disruption - incoming)
