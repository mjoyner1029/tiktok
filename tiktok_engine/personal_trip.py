"""Coverage-first chronological story planning for personal travel edits.

A clip contributes one continuous excerpt; a reference suggests shot cadence
and appearance, never determines how many input clips survive.
"""
from __future__ import annotations

from datetime import datetime, timezone
from statistics import median
from .personal_edit import FPS, FULL_TRIP_MIN_FRAMES, MAX_OUTPUT_SEC, EditError


def capture_order(sources):
    """Use capture timestamps only when every source has a valid timestamp."""
    times = []
    try:
        for media in sources:
            stamp = datetime.fromisoformat(media.capture_time.replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                raise ValueError("capture timestamp lacks timezone")
            times.append(stamp.astimezone(timezone.utc))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return list(range(len(sources))), "upload_order", [1] * len(sources)
    order = sorted(range(len(sources)), key=lambda i: (times[i], i))
    chapters = []
    chapter = 1
    for j, source in enumerate(order):
        if j and (times[source] - times[order[j - 1]]).total_seconds() >= 7200:
            chapter += 1
        chapters.append(chapter)
    return order, "capture_time", chapters


def trip_lengths(capacities, reference_lengths):
    """Give each source a readable excerpt; scale the cadence within 180 s.

    This is not the combined raw duration, and no clip loses its slot to a
    longer clip. Short valid sources contribute their available frames.
    """
    if not capacities or not reference_lengths or min(capacities) < FULL_TRIP_MIN_FRAMES:
        raise EditError("Full-trip planning needs usable footage and reference shots.")
    count = len(capacities)
    indices = [round(j * (len(reference_lengths) - 1) / max(1, count - 1)) for j in range(count)]
    center = max(1, median(reference_lengths))
    floors = [min(c, max(FULL_TRIP_MIN_FRAMES, round(.85 * FPS))) for c in capacities]
    # Longer recorded moments earn a slightly longer excerpt. Reference
    # rhythm creates contrast in dwell times without driving total runtime.
    desired = [min(cap, max(low, round(min(2.25 * FPS, max(1.15 * FPS, cap * .31))
                       * min(1.45, max(.75, reference_lengths[idx] / center)))))
               for cap, low, idx in zip(capacities, floors, indices)]
    budget = MAX_OUTPUT_SEC * FPS
    if sum(floors) > budget:
        raise EditError("Full-trip footage needs multiple parts. Split the upload into chronological groups.")
    if sum(desired) > budget:
        extra = budget - sum(floors)
        wants = [d - f for d, f in zip(desired, floors)]
        denom = sum(wants)
        lengths = [f + extra * w // denom for f, w in zip(floors, wants)]
        for j in sorted(range(count), key=lambda i: (-(extra * wants[i] % denom), i))[:budget-sum(lengths)]:
            lengths[j] += 1
    else:
        lengths = desired
    return indices, lengths


def window_starts(capacity, length, cuts):
    """Candidate excerpt starts within continuous scenes, avoiding cut crossings."""
    spans = [(a, b) for a, b in zip([0, *cuts], [*cuts, capacity]) if b-a >= length]
    if not spans:
        spans = [(0, capacity)]
    # Prefer the longest continuous scene, then compare distinct internal
    # excerpts. Keep decode work bounded even for lengthy inputs.
    starts = set()
    for a, b in sorted(spans, key=lambda p: (-(p[1]-p[0]), p[0]))[:2]:
        spare = b-a-length
        starts.add(a + round(.15 * spare))
        starts.add(a + round(.55 * spare))
    return sorted(starts)


def choose_window(media, capacity, length, cuts, wanted):
    from . import personal_batch, personal_direction, personal_style
    best = None
    errors = []
    candidates = window_starts(capacity, length, cuts)
    for start in candidates:
        try:
            decoded = personal_style.decode(media.path, start/FPS, min(length, 24))
            if len(decoded) < min(length, FULL_TRIP_MIN_FRAMES):
                raise EditError("Insufficient frames at the selected seek.")
            cue = personal_direction.describe(decoded, media.width/media.height)
            quality = personal_batch.quality_score(decoded)
            # Match visual energy/framing and favor usable exposure/detail.
            # These are local pixel cues, not semantic recognition.
            score = personal_direction._shot_cost(wanted, cue) - .16 * quality
            rank = (score, start)
            if best is None or rank < best[0]:
                best = (rank, start)
        except (EditError, ValueError) as exc:
            errors.append(exc)
    if best is not None:
        return best[1]
    # A clean initial screen may be valid even if every later seek fails.
    try:
        decoded = personal_style.decode(media.path, 0, min(length, 24))
        if len(decoded) >= min(length, FULL_TRIP_MIN_FRAMES):
            return 0
    except (EditError, ValueError) as exc:
        errors.append(exc)
    raise EditError("A screened source could not be decoded in any excerpt window. No incomplete full-trip edit was saved.") from (errors[-1] if errors else None)


def assert_coverage(source_numbers, assignments, lengths, capacities, uploaded, skipped):
    """Validate all usable sources exactly once and every upload accounted for."""
    used = [source for source, _ in assignments]
    excluded = [item["source"] for item in skipped]
    if (len(used) != len(lengths) or len(used) != len(capacities)
            or sorted(used) != list(range(len(capacities)))
            or len(set(source_numbers)) != len(source_numbers)
            or len(set(excluded)) != len(excluded)
            or set(excluded) & set(source_numbers)
            or set(excluded) | set(source_numbers) != set(range(1, uploaded + 1))):
        raise EditError("Full-trip coverage check failed: an input is missing, duplicated, or unaccounted for.")
    for (idx, start), n in zip(assignments, lengths):
        if start < 0 or n < FULL_TRIP_MIN_FRAMES or start+n > capacities[idx]:
            raise EditError("Full-trip excerpt is out of bounds.")
    manifest = []
    timeline = 0
    for (idx, start), n in zip(assignments, lengths):
        manifest.append({"source": source_numbers[idx], "video": 1,
                         "output_start_frame": timeline, "output_end_frame": timeline+n,
                         "source_start_frame": start, "source_end_frame": start+n})
        timeline += n
    return manifest

