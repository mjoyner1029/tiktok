"""Local transient analysis for explicitly selected reference soundtracks."""

from __future__ import annotations

from bisect import bisect_left
from itertools import accumulate
from pathlib import Path
import shutil
import subprocess

import numpy as np


RATE = 11025
WINDOW = 512
HOP = 128


def audio_onsets(samples: np.ndarray, fps: int = 30) -> list[int]:
    """Estimate strong transients in seconds, quantized to editor frames."""
    if len(samples) < RATE:
        return []
    signal = samples.astype(np.float32) / 32768
    if np.max(np.abs(signal)) < 0.01:
        return []
    padded = np.pad(signal, (WINDOW // 2, WINDOW // 2))
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    magnitude = np.abs(np.fft.rfft(windows * np.hanning(WINDOW), axis=1))
    # Log spectral flux detects a new attack more robustly than loudness alone.
    low = np.log1p(4 * magnitude[:, 2:10])
    rest = np.log1p(4 * magnitude[:, 10:150])
    flux = np.r_[
        0.0,
        0.60 * np.maximum(np.diff(low, axis=0), 0).mean(axis=1)
        + 0.40 * np.maximum(np.diff(rest, axis=0), 0).mean(axis=1),
    ]
    # Keep high-confidence peaks; constant hum and isolated noise must not
    # become a fabricated beat grid. Close peaks share one onset.
    local = np.lib.stride_tricks.sliding_window_view(np.pad(flux, (12, 12), mode="edge"), 25)
    floor = np.median(local, axis=1)
    limit = max(0.04, float(np.quantile(flux, 0.88)))
    mask = (
        (flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:])
        & (flux[1:-1] >= limit) & (flux[1:-1] >= 1.8 * floor[1:-1] + 0.025)
    )
    peaks = np.flatnonzero(mask) + 1
    selected = []
    for peak in peaks:
        if selected and peak - selected[-1] < 10:
            if flux[peak] > flux[selected[-1]]:
                selected[-1] = peak
        else:
            selected.append(peak)
    return sorted({round(p * HOP * fps / RATE) for p in selected})


def read_onsets(path: Path, maximum_seconds: float, fps: int) -> list[int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    try:
        data = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-protocol_whitelist", "file",
             "-format_whitelist", "mov,matroska,avi,mpegts,mxf", "-i", str(path),
             "-map", "0:a:0", "-vn", "-sn", "-ac", "1", "-ar", str(RATE),
             "-t", f"{maximum_seconds:.4f}", "-f", "s16le", "pipe:1"],
            capture_output=True, timeout=30, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return audio_onsets(np.frombuffer(data[:len(data) // 2 * 2], dtype="<i2"), fps)


def _closest(frame, onsets):
    at = bisect_left(onsets, frame)
    neighbors = onsets[max(0, at-1):at+1]
    return min(neighbors, key=lambda n: (abs(n-frame), n), default=None)


def _hits(cuts, onsets, tolerance=1):
    return sum((p := _closest(cut, onsets)) is not None and abs(p - cut) <= tolerance for cut in cuts)


def supported(cuts: list[int], onsets: list[int], end: int) -> bool:
    """Do the source cuts actually land on attacks more often than offbeats?"""
    if len(cuts) < 6 or len(onsets) < 6:
        return False
    observed = _hits(cuts, onsets, tolerance=1) / len(cuts)
    controls = []
    for offset in (-7, -4, 4, 7):
        shifted = [c + offset for c in cuts if 0 < c + offset < end]
        if shifted:
            controls.append(_hits(shifted, onsets) / len(shifted))
    return bool(controls and observed >= 0.38 and observed >= float(np.mean(controls)) + 0.13)


def snap_cuts(lengths: list[int], onsets: list[int], minimum: int, audio_end: int):
    """Adjust only nearby cuts, preserving total runtime and legal shot sizes."""
    bounds = [0, *accumulate(lengths)]
    for i, frame in enumerate(bounds[1:-1], 1):
        if frame >= audio_end:
            break
        pick = _closest(frame, onsets)
        if pick is None or abs(pick - frame) > 2 or pick >= audio_end:
            continue
        if pick - bounds[i - 1] >= minimum and bounds[i + 1] - pick >= minimum:
            bounds[i] = pick
    return [b - a for a, b in zip(bounds, bounds[1:])]
