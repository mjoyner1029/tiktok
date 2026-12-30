"""Measure encoded output, then try one bounded correction on actual pixels.

Inspired by Cutscene's MIT-licensed reference measurement / comparison
workflow (BryceOB13/cutscene, f1b011dd253f25dcd2048ab1198321e6c3de7fa5).
This implementation uses the existing Reference Cut color fitter. A numerical
difference is not an aesthetic quality score or proof of a creator's style.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import personal_filmcraft as film, personal_look as look
from .personal_edit import FPS, EditError, _frame_count
from .personal_style import decode

# Review short windows from the start, middle and end of the actual encoded
# shot. Always bounded in storage, and require enough frames for an even/odd
# split. At most one alternate full-resolution render per reviewed shot.
MIN_FRAMES = 12
MAX_REVISIONS = 12
MIN_IMPROVEMENT = 0.05
MIN_DELTA = 0.005


def sample_encoded(path: Path, frames: int):
    if frames <= 24:
        return decode(path, 0, frames)
    n = 8
    starts = [0, (frames - n) // 2, frames - n]
    return np.concatenate([decode(path, start / FPS, n) for start in starts])


def split_frames(pixels):
    if len(pixels) < MIN_FRAMES:
        return None
    return pixels[::2], pixels[1::2]


def _clipped(frames):
    # Compare extreme *luma*, not merely a saturated channel.
    y = frames.astype(np.float32) @ np.array([.2126, .7152, .0722], dtype=np.float32)
    return float(np.mean((y < 4) | (y > 251)))


def _safe_change(base, candidate):
    if base.shape != candidate.shape:
        return False
    if _clipped(candidate) > _clipped(base) + .02:
        return False
    a = look.sample(base)
    b = look.sample(candidate)
    skin = film.skin_weight(a) >= .8
    if np.count_nonzero(skin) >= 8:
        x = np.arctan2(a[skin, 2], a[skin, 1])
        y = np.arctan2(b[skin, 2], b[skin, 1])
        if np.quantile(np.abs((y-x+np.pi) % (2*np.pi)-np.pi), .90) > np.deg2rad(8):
            return False
    return True


def review_shot(reference, baseline: Path, candidate: Path, frames: int,
                lut: Path, render, *, allow_revision=True):
    """Return a JSON-safe measured review. Replace baseline only on acceptance.

    render(lut, candidate) must render *the same source and edit* with the
    residual CUBE after the initial creative grade. Candidate errors preserve
    the already encoded baseline. No paths or extracted pixels enter reports.
    """
    report = {"status": "unmeasured", "initial_distance": None,
              "candidate_distance": None, "selected_distance": None,
              "attempted": False, "accepted": False}
    if frames < MIN_FRAMES or len(reference) < MIN_FRAMES:
        report["reason"] = "Insufficient stable temporal samples"
        return report
    try:
        base_pixels = sample_encoded(baseline, frames)
        base_split = split_frames(base_pixels)
        ref_split = split_frames(reference)
        if base_split is None or ref_split is None:
            report["reason"] = "Insufficient decoded temporal samples"
            return report
        ref_train, ref_check = ref_split
        base_train, base_check = base_split
        initial = look.distance(ref_check, base_check)
        report.update(status="measured", initial_distance=round(initial, 6),
                      selected_distance=round(initial, 6))
        if not allow_revision:
            report["reason"] = "Revision budget exhausted"
            return report
        if initial <= MIN_DELTA:
            report["reason"] = "Small residual, no change needed"
            return report
        correction = look.fit(ref_train, base_train)
        if correction is None:
            report["reason"] = "No safe useful residual grade"
            return report
        look.write_lut(correction, lut)
        report["attempted"] = True
        render(lut, candidate)
        if _frame_count(candidate) != frames:
            report["reason"] = "Candidate frame-count mismatch"
            return report
        trial = sample_encoded(candidate, frames)
        if trial.shape != base_pixels.shape:
            report["reason"] = "Candidate sample-count mismatch"
            return report
        trial_check = trial[1::2]
        distance = look.distance(ref_check, trial_check)
        report["candidate_distance"] = round(distance, 6)
        if not _safe_change(base_check, trial_check):
            report["reason"] = "Candidate introduced clipping or skin hue change"
        elif distance >= initial - max(MIN_DELTA, MIN_IMPROVEMENT * initial):
            report["reason"] = "Candidate did not improve the validation samples enough"
        else:
            candidate.replace(baseline)
            report.update(status="corrected", accepted=True, selected_distance=round(distance, 6),
                          reason="Encoded replacement improved the temporal validation samples")
    except (EditError, OSError, ValueError, FloatingPointError):
        report["reason"] = "Optional review/correction could not be measured; baseline retained"
    return report


def cadence_evidence(expected, observed, total, ignored=(), tolerance=3):
    """One-to-one matches of observed hard boundaries, in frame units.

    Cuts inside transition/flash windows are not used as hard-cut evidence.
    Missing detections are inconclusive, not proof that a shot was absent.
    """
    wanted = sorted(set(x for x in expected if 0 < x < total))
    actual = sorted(set(round(x * FPS) for x in observed
                        if math.isfinite(x) and 0 < round(x * FPS) < total
                        and not any(a <= round(x * FPS) < b for a, b in ignored)))
    available = actual[:]
    misses, matches = [], []
    for frame in wanted:
        near = [x for x in available if abs(x-frame) <= tolerance]
        if near:
            picked = min(near, key=lambda x: (abs(x-frame), x))
            available.remove(picked)
            matches.append(abs(picked-frame))
        else:
            misses.append(frame)
    return {
        "planned_hard_boundaries": len(wanted),
        "observed_near_plan": len(matches),
        "unconfirmed": [round(x/FPS, 3) for x in misses],
        "unplanned_detected": [round(x/FPS, 3) for x in available],
        "max_matched_offset_frames": max(matches) if matches else None,
        "tolerance_frames": tolerance,
        "method": "Visual scene-change evidence, not exact transition or shot identity verification",
    }
