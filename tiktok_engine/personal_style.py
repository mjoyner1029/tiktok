"""Local visual inference and transition rendering for Reference Cut.

All cues are measurements from flattened pixels, not recovered editor settings.
The render pass only sees pixels from the user's footage.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from . import personal_color as color
from . import personal_filmcraft as filmcraft
from . import personal_flash as flash
from . import personal_type as typography
from . import personal_motion_fx as motion_fx
from . import personal_hyperframes as hf
from .personal_edit import FPS, MIN_SHOT_FRAMES, EditError, _active_crop_filter, _input

# Frame-for-frame timing at low cost. Descriptor quantiles use unmasked pixels;
# camera and transition measurements use downsampled grayscale.
W, H = 128, 72
cv2.setNumThreads(1)
cv2.setRNGSeed(0)


@dataclass(frozen=True)
class Transition:
    frame: int
    kind: str
    before: int = 0
    after: int = 0
    strength: float = 0.0
    direction: str = ""
    light: flash.Light | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Motion:
    zoom: float = 0.0
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True)
class Visual:
    activity: float
    detail: float
    saliency: tuple[float, float] = (0.5, 0.5)


def decode(path: Path, start: float, count: int) -> np.ndarray:
    """Decode at most count frames; no original reference pixels go to the renderer."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise EditError("Install FFmpeg to analyze the reference.")
    try:
        call = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-filter_threads",
                "2",
                "-ss",
                f"{start:.6f}",
                *_input(path),
                "-map",
                "0:V:0",
                "-an",
                "-sn",
                "-vf",
                color.pipeline(f"fps={FPS}:start_time=0:round=near,scale={W}:{H}", color.normalize(path)),
                "-frames:v",
                str(count),
                "-pix_fmt",
                "rgb24",
                "-c:v",
                "rawvideo",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=120,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise EditError("Could not analyze the video frames locally.") from exc
    if not call.stdout or len(call.stdout) % (W * H * 3):
        raise EditError("A clip had no decodable video in its selected time range.")
    return np.frombuffer(call.stdout, np.uint8).reshape(-1, H, W, 3)


def gray(frames: np.ndarray) -> np.ndarray:
    return np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames])


def _diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.absdiff(a, b).mean())


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    av, bv = a - a.mean(), b - b.mean()
    return float(np.mean(av * bv) / max(1.0, float(av.std() * bv.std())))


def _blend_fit(frames: np.ndarray, start: int, end: int) -> float:
    """Score a sustained monotonic mixture of two distinct endpoint images."""
    # Use few pixels/frames; camera/object movement does not normally fit one
    # global opacity ramp with small per-pixel residuals.
    samples = frames[np.linspace(start, end, 7).round().astype(int), ::4, ::4]
    data = samples.astype(np.float32).reshape(7, -1)
    a, b = data[0], data[-1]
    delta = b - a
    if np.mean(abs(delta)) < 17 or _correlation(a, b) > 0.78:
        return 0.0
    denom = float(delta @ delta)
    alpha = (data[1:-1] - a) @ delta / denom
    fit = a + alpha[:, None] * delta
    error = float(np.mean(abs(data[1:-1] - fit)) / np.mean(abs(delta)))
    gradual = (
        np.all(np.diff(alpha) > 0.075)
        and 0.05 < alpha[0] < 0.39
        and 0.61 < alpha[-1] < 0.95
        and error < 0.21
    )
    return max(0.0, 1.0 - 2.8 * error) if gradual else 0.0


def _wipe_fit(frames: np.ndarray, start: int, end: int) -> tuple[float, str]:
    """Fit a single monotone moving boundary between two endpoint images."""
    points = np.linspace(start, end, 7).round().astype(int)
    samples = frames[points, ::4, ::4].astype(np.float32)
    a, b = samples[0], samples[-1]
    delta = b - a
    separation = float(np.mean(np.abs(delta)))
    if separation < 23:
        return 0.0, ""
    interior = samples[1:-1]
    da, db = np.abs(interior - a), np.abs(interior - b)
    delta_norm = float(np.sum(delta * delta))
    alpha = np.clip(np.sum((interior - a) * delta, axis=(1, 2)) / delta_norm, 0, 1)
    blend_error = float(np.mean(np.abs(interior - (a + alpha[:, None, None] * delta))))
    if blend_error < separation * 0.19:
        return 0.0, ""  # hard cut, dissolve, or too little spatial evidence
    best = (0.0, "")
    for axis, dirs in ((1, ("right", "left")), (2, ("down", "up"))):
        changes = (db - da).sum(axis=axis)
        for reverse, direction in enumerate(dirs):
            d = changes[:, ::-1] if reverse else changes
            costs = np.cumsum(d, axis=1)
            seam = np.argmin(costs, axis=1) + 1
            positions = seam / d.shape[1]
            loss = float(
                np.mean(da.sum(axis=(1, 2)) + costs[np.arange(len(costs)), seam - 1])
                / a.size
            )
            if (
                np.all(np.diff(positions) >= 0.06)
                and 0.06 <= positions[0] <= 0.40
                and 0.60 <= positions[-1] <= 0.94
                and loss < separation * 0.18
                and loss < blend_error * 0.62
            ):
                score = 1 - loss / separation
                if score > best[0]:
                    best = (score, direction)
    return best


def find_flash_pulses(rgb: np.ndarray) -> dict[int, float]:
    """Detect brief exposure peaks inside the same image, not just at cuts."""
    images = gray(rgb)
    pulses = {}
    for i in range(1, len(images) - 1):
        a, peak, b = images[i - 1 : i + 2].astype(np.float32)
        if float(np.mean(np.abs(a - b))) > 26:
            continue
        surround = (a + b) * 0.5
        rise = peak - surround
        avg = float(rise.mean())
        full = avg >= 43 and float(np.mean(rise > 28)) >= .65
        # A light leak can bloom across one side without whitening the whole
        # frame. Require returning anatomy and a large one-sided bright gain.
        concentrated = (
            avg >= 15 and float(np.mean(rise > 55)) >= .19
            and float(np.mean(rise < -24)) < .10 and float(np.mean(np.abs(a-b))) < 17
        )
        if not (full or concentrated):
            continue
        pulses[i] = round(min(0.9, avg / max(60, 255 - float(surround.mean()))), 3)
    return pulses


def _flow(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float] | None:
    points = cv2.goodFeaturesToTrack(a, 60, 0.025, 6)
    if points is None or len(points) < 9:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        a, b, points, None, winSize=(21, 21), maxLevel=2
    )
    if moved is None or status is None:
        return None
    keep = status[:, 0] == 1
    if int(keep.sum()) < 8:
        return None
    old, new = points[keep], moved[keep]
    transform, inliers = cv2.estimateAffinePartial2D(
        old, new, ransacReprojThreshold=1.7
    )
    if transform is None or inliers is None or float(inliers.mean()) < 0.65:
        return None
    if np.ptp(old[:, 0, 0]) < W * 0.32 or np.ptp(old[:, 0, 1]) < H * 0.30:
        return None
    s = float(np.hypot(transform[0, 0], transform[1, 0]))
    if not 0.85 <= s <= 1.18:
        return None
    center = np.array([W / 2, H / 2])
    dx, dy = transform[:, :2] @ center + transform[:, 2] - center
    return s, float(dx / W), float(dy / H), float(inliers.mean())


def measure_motion(frames: np.ndarray) -> Motion:
    if len(frames) < 7:
        return Motion()
    images = gray(frames)
    stride = max(1, (len(images) - 1) // 9)
    indices = list(range(0, len(images) - stride, stride))[:9]
    pairs = [m for i in indices if (m := _flow(images[i], images[i + stride]))]
    if len(pairs) < max(3, math.ceil(len(indices) * 0.65)):
        return Motion()
    rates = np.array([[math.log(p[0]), p[1], p[2]] for p in pairs])
    median = np.median(rates, axis=0)
    agree = np.mean(np.sign(rates) == np.sign(median), axis=0)
    estimates = np.where(agree >= 0.75, median * (len(images) - 1) / stride, 0.0)
    z, x, y = estimates
    return Motion(
        float(np.clip(z, -0.23, 0.23)) if abs(z) >= 0.025 else 0.0,
        float(np.clip(x, -0.18, 0.18)) if abs(x) >= 0.035 else 0.0,
        float(np.clip(y, -0.18, 0.18)) if abs(y) >= 0.035 else 0.0,
    )


def describe(frames: np.ndarray) -> Visual:
    images = gray(frames[: min(len(frames), 30)])
    activity = (
        float(np.median([_diff(a, b) for a, b in pairwise(images)]))
        if len(images) > 1
        else 0.0
    )
    edges = np.abs(cv2.Laplacian(images[len(images) // 2], cv2.CV_32F))
    # An edge centroid is a framing cue, not subject recognition.
    edges[: H // 8] = 0
    edges[-H // 8 :] = 0
    edges[:, : W // 8] = 0
    edges[:, -W // 8 :] = 0
    mid = float(edges.sum())
    if mid > 10:
        x = float(edges.sum(axis=0) @ np.linspace(0, 1, W) / mid)
        y = float(edges.sum(axis=1) @ np.linspace(0, 1, H) / mid)
    else:
        x, y = 0.5, 0.5
    return Visual(activity, mid / (W * H), (x, y))


def _impulse(frames: np.ndarray, means: np.ndarray, cut: int) -> Transition | None:
    peak = max(
        range(max(0, cut - 2), min(len(means), cut + 3)),
        key=lambda n: abs(
            means[n]
            - (means[max(0, cut - 4)] + means[min(len(means) - 1, cut + 3)]) / 2
        ),
    )
    if peak < 2 or peak + 3 >= len(means):
        return None
    pre, post = float(means[peak - 2]), float(means[peak + 3])
    image = frames[peak]
    level = float(means[peak])
    white = level > 208 and level - max(pre, post) > 58 and np.mean(image > 200) > 0.72
    black = level < 32 and min(pre, post) - level > 39 and np.mean(image < 55) > 0.72
    if not white and not black:
        return None
    if abs(level - float(means[peak + 2])) < 25:
        return None  # not an impulse if the new shot stays this bright/dark
    strength = float(
        np.clip(
            (level - max(pre, post) if white else min(pre, post) - level) / 125,
            0.4,
            0.95,
        )
    )
    return Transition(peak, "white_flash" if white else "dip_to_black", 2, 3, strength)


def analyze_boundaries(rgb: np.ndarray, raw_cuts: list[int], *, aspect: float = W / H) -> list[Transition]:
    """Find native cuts plus high-confidence fades, dissolves and short flashes."""
    images = gray(rgb)
    end = len(images)
    means = images.mean(axis=(1, 2))
    valid = sorted({c for c in raw_cuts if 2 <= c < end - 2})
    claimed: set[int] = set()
    report: list[Transition] = []
    for cut in valid:
        flash = _impulse(images, means, cut)
        if flash and all(abs(flash.frame - t.frame) > 5 for t in report):
            report.append(flash)
            claimed.update(x for x in valid if abs(x - flash.frame) <= 4)
    # Transitions missed by hard-cut detectors: scan at ~10 fps, first narrow to
    # neighborhoods that exhibit nontrivial change. Endpoints must fit a visual mix.
    candidates: list[tuple[float, int, int, str, str]] = []
    for center in sorted(set(range(6, end - 6, 3)) | set(valid)):
        if any(abs(t.frame - center) <= 6 for t in report):
            continue
        for half in (4, 6, 9, 11):
            a, b = center - half, center + half
            if a < 0 or b >= end:
                continue
            score, direction = _wipe_fit(images, a, b)
            if direction:
                candidates.append((score, center, half, "directional_wipe", direction))
            else:
                score = _blend_fit(images, a, b)
                if score >= 0.55:
                    candidates.append((score, center, half, "dissolve", ""))
                else:
                    score, direction = hf.iris_fit(images, a, b, aspect)
                    if direction:
                        candidates.append((score, center, half, "radial_iris", direction))
    for score, center, half, kind, direction in sorted(
        candidates, key=lambda x: (-x[0], -x[2], x[1])
    ):
        if any(abs(t.frame - center) <= t.after + half for t in report):
            continue
        report.append(
            Transition(center, kind, half, half + 1, round(score, 2), direction)
        )
        claimed.update(x for x in valid if abs(x - center) <= half)
    for cut in valid:
        if cut in claimed:
            continue
        # Distinguish a radial approach/release from directional whip travel.
        # Both require a fast coherent movement and a visible near-cut blur.
        outbound = _flow(images[cut - 2], images[cut - 1])
        inbound = _flow(images[cut], images[cut + 1])
        follow = _flow(images[cut + 1], images[cut + 2])
        meaningful = [
            m for m in (outbound, inbound, follow)
            if m and max(abs(m[1]), abs(m[2])) > 0.048
        ]
        blur = min(
            float(cv2.Laplacian(images[i], cv2.CV_32F).var()) for i in (cut - 1, cut)
        )
        sharp = max(
            float(cv2.Laplacian(images[i], cv2.CV_32F).var())
            for i in (max(0,cut-3),min(end-1,cut+3))
        )
        blurred = sharp >= 36 and blur / sharp < 0.57
        if (
            blurred and outbound and inbound
            and outbound[0] >= 1.037 and inbound[0] <= .968
            and max(abs(v) for v in (*outbound[1:3],*inbound[1:3])) < .052
        ):
            power = min(.23, max(.08, 1.35 * (outbound[0] - inbound[0])))
            report.append(Transition(cut, "cross_zoom", 4, 4, power))
        elif meaningful and blurred:
            _, x, y, _ = max(meaningful, key=lambda m: max(abs(m[1]), abs(m[2])))
            direction = (
                ("right" if x > 0 else "left") if abs(x) >= abs(y)
                else ("down" if y > 0 else "up")
            )
            report.append(Transition(cut, "whip_blur", 3, 3,
                                     min(.23, max(.075, 1.8 * max(abs(x),abs(y)))), direction))
        else:
            jump = _diff(images[cut - 1], images[cut])
            report.append(Transition(cut, "hard_cut" if jump >= 32 else "unclassified"))
    # Avoid duplicate micro-shots, and record an explicit fallback for noisy hits.
    ordered: list[Transition] = []
    for event in sorted(report, key=lambda t: t.frame):
        if event.frame < MIN_SHOT_FRAMES or end - event.frame < MIN_SHOT_FRAMES:
            continue
        if ordered and event.frame - ordered[-1].frame < MIN_SHOT_FRAMES:
            if event.before and not ordered[-1].before:
                ordered[-1] = event
        else:
            ordered.append(event)
    return ordered


def motion_filter(motion: Motion, width: int, height: int, frames: int) -> str:
    if motion == Motion():
        return ""
    z0, z1 = 1 + max(0.0, -motion.zoom), 1 + max(0.0, motion.zoom)
    if motion.x or motion.y:
        z0, z1 = max(1.10, z0), max(1.10, z1)
    pct = f"on/{max(1, frames - 1)}"
    if motion.zoom > 0:
        z1 = max(z1, z0 + motion.zoom)
    if motion.zoom < 0:
        z0 = max(z0, z1 - motion.zoom)
    # Negate measured image travel to reproduce it by moving the crop.
    x, y = 0.5 - math.copysign(0.5, motion.x or 1), 0.5 - math.copysign(
        0.5, motion.y or 1
    )
    travel_x, travel_y = min(1, abs(motion.x) * 6), min(1, abs(motion.y) * 6)
    axis = (
        lambda delta, origin: f"0.5+({origin:.3f}-{pct}*{2 * origin - 1:.3f}-0.5)*{delta:.3f}"
    )
    return (
        f"zoompan=z='{z0:.4f}+({z1-z0:.4f})*{pct}':"
        f"x='(iw-iw/zoom)*({axis(travel_x, x)})':y='(ih-ih/zoom)*({axis(travel_y, y)})':"
        f"d=1:s={width}x{height}:fps={FPS}"
    )


def ranges(events: list[Transition], total: int) -> list[tuple[int, int, Transition]]:
    windows = []
    for i, t in enumerate(events):
        if not t.before:
            continue
        low = (events[i - 1].frame + t.frame) // 2 + 1 if i else 0
        high = (
            (events[i + 1].frame + t.frame) // 2 + 1 if i + 1 < len(events) else total
        )
        start, end = max(low, t.frame - t.before), min(high, t.frame + t.after)
        if start + 2 < end and start < t.frame < end:
            windows.append((start, end, t))
    return windows


def _effects(buf: list[np.ndarray], split: int, event: Transition):
    a_frames, b_frames = buf[:split], buf[split:]
    for i, image in enumerate(buf):
        p = i / max(1, len(buf) - 1)
        if event.kind in {"dissolve", "directional_wipe", "radial_iris", "whip_blur", "cross_zoom"}:
            # Use real motion on both sides, not a frozen cut frame from one.
            a = motion_fx.moving_sample(a_frames,p)
            b = motion_fx.moving_sample(b_frames,p)
            if event.kind in {"whip_blur","cross_zoom"}:
                strength = event.strength if event.strength <= .26 else event.strength*.24
                yield motion_fx.transform_transition(a,b,p,event.kind,strength,event.direction)
            else:
                alpha = (
                    filmcraft.wipe_mask(image.shape[1], image.shape[0], event.direction, p)
                    if event.kind == "directional_wipe" else
                    hf.iris_mask(image.shape[1], image.shape[0], p, event.direction)[..., None]
                    if event.kind == "radial_iris" else p
                )
                yield filmcraft.linear_mix(a, b, alpha)
        else:
            distance = abs(i - split + 0.35) / max(1, split if i < split else len(buf) - split)
            alpha = max(0.0, 1-distance)*event.strength
            if event.kind == "white_flash" and event.light is not None:
                yield flash.render(image,event.light,max(0.0,1-distance))
            else:
                fill = np.full_like(image,255 if event.kind=="white_flash" else 0)
                yield cv2.addWeighted(image,1-alpha,fill,alpha,0)


def render_transitions(
    plate: Path,
    output: Path,
    width: int,
    height: int,
    total: int,
    windows: list[tuple[int, int, Transition]],
    *, pulses: dict[int, flash.Light] | None = None,
) -> None:
    """Replace transition windows in place without altering frame count or audio."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise EditError("Install FFmpeg to render transitions.")
    head = [ffmpeg, "-v", "error", "-nostdin", "-y"]
    decode_args = [
        *head,
        *_input(plate),
        "-map",
        "0:v",
        "-an",
        "-c:v",
        "rawvideo",
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    encode_args = [
        *head,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        *color.SDR_TAGS,
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-video_track_timescale",
        "30000",
        str(output),
    ]
    pulses = pulses or {}
    framesize = width * height * 3
    reader = writer = None
    try:
        with tempfile.TemporaryFile() as errors:
            reader = subprocess.Popen(
                decode_args, stdout=subprocess.PIPE, stderr=errors
            )
            writer = subprocess.Popen(encode_args, stdin=subprocess.PIPE, stderr=errors)
            assert reader.stdout is not None and writer.stdin is not None
            events = iter(windows)
            event = next(events, None)
            buf: list[np.ndarray] = []
            for i in range(total):
                data = reader.stdout.read(framesize)
                if len(data) != framesize:
                    raise EditError(
                        "A transition was missing source frames; no partial edit was saved."
                    )
                if event is not None and event[0] <= i < event[1]:
                    buf.append(np.frombuffer(data, np.uint8).reshape(height, width, 3))
                    if i + 1 == event[1]:
                        for j, image in enumerate(_effects(buf, event[2].frame - event[0], event[2]), event[0]):
                            pulse = pulses.get(j)
                            writer.stdin.write((flash.render(image, pulse) if pulse else image).tobytes())
                        buf.clear()
                        event = next(events, None)
                elif i in pulses:
                    image = np.frombuffer(data, np.uint8).reshape(height, width, 3)
                    writer.stdin.write(flash.render(image, pulses[i]).tobytes())
                else:
                    writer.stdin.write(data)
            reader.stdout.close()
            writer.stdin.close()
            if writer.wait(timeout=60) or reader.wait(timeout=60):
                raise EditError("Could not encode the matched transitions.")
    except (OSError, subprocess.SubprocessError) as exc:
        raise EditError("Could not render the matched transitions.") from exc
    finally:
        for process in (reader, writer):
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()


@dataclass(frozen=True)
class Viewfinder:
    left: float
    right: float
    y: float
    height: float
    left_marks: bool
    right_marks: bool
    left_width: float = 0.074
    right_width: float = 0.082
    ink_weight: float = 0.54
    reference_aspect: float = 16 / 9
    face: str | None = None
    face_score: float = 0.0
    standalone_rec: bool = False


def viewfinder_geometry(
    frames: np.ndarray, aspect: float = 16 / 9
) -> Viewfinder | None:
    """Look for a pair of persistent, compact side labels on changing footage.

    Measure geometry and ink coverage. No OCR or source pixels are retained.
    """
    if len(frames) < 8:
        return None
    n, h, w = frames.shape
    if n > 72:
        frames = frames[np.linspace(0, n - 1, 72).round().astype(int)]
    a = frames.astype(np.float32)
    if float(np.median(a.std(axis=0))) < 14:
        return None  # a static scene cannot establish which marks are overlays
    detail = np.stack([im - cv2.GaussianBlur(im, (0, 0), 1.2) for im in a])
    mask = (
        (np.quantile(detail, 0.25, axis=0) > 10)
        & (np.median(a, axis=0) > 156)
        & (a.std(axis=0) < 48)
    )
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    labels, marks = [], []
    for x, y, width, height, area in boxes[1:]:
        cx, cy = (x + width / 2) / w, (y + height / 2) / h
        if not 0.24 < cy < 0.76:
            continue
        if 3 <= width <= w * 0.085 and 0.018 <= height / h <= 0.085 and area >= 18:
            labels.append((x, y, width, height, cx, cy))
        if 2 <= width <= 10 and 2 <= height <= 10 and 3 <= area <= 28:
            marks.append((cx, cy))

    def cluster(components, side):
        found = []
        for _, _, _, _, _, row in components:
            group = [b for b in components if abs(b[5] - row) < 0.021]
            if len(group) < 2:
                continue
            left = min(b[0] for b in group)
            right = max(b[0] + b[2] for b in group)
            if not 0.033 <= (right - left) / w <= 0.16:
                continue
            if any(abs(s[1] - row) < 0.02 for s in found):
                continue
            height = float(np.median([b[3] for b in group])) / h
            top = min(b[1] for b in group)
            bottom = max(b[1] + b[3] for b in group)
            density = float(mask[top:bottom, left:right].mean())
            found.append(
                (
                    (left if side == "left" else right) / w,
                    row,
                    height,
                    (right - left) / w,
                    density,
                )
            )
        return found

    left = cluster([b for b in labels if 0.072 < b[4] < 0.31], "left")
    right = cluster([b for b in labels if 0.69 < b[4] < 0.928], "right")
    pairs = [
        (l, r)
        for l in left
        for r in right
        if abs(l[1] - r[1]) < 0.028 and 0.63 < l[2] / r[2] < 1.6
    ]
    if not pairs:
        # Some references use a wider title on the other side. A persistent
        # left label flanked by plus marks can still supply the REC geometry.
        for l in left:
            cx, cy, height, width, density = l
            if sum(x < cx and abs(y-cy) < .024 for x,y in marks) >= 2:
                return Viewfinder(cx, 1-cx, cy, height, True, False, width, width,
                                  density, aspect, standalone_rec=True)
        return None
    l, r = min(pairs, key=lambda pair: abs(pair[0][1] - pair[1][1]))
    cy, height = (l[1] + r[1]) / 2, (l[2] + r[2]) / 2
    return Viewfinder(
        float(l[0]),
        float(r[0]),
        float(cy),
        float(height),
        sum(cx < l[0] and abs(y - cy) < 0.024 for cx, y in marks) >= 2,
        sum(cx > r[0] and abs(y - cy) < 0.024 for cx, y in marks) >= 2,
        float(l[3]),
        float(r[3]),
        float((l[4] + r[4]) / 2),
        aspect,
    )


def detect_viewfinder(path: Path, aspect: float = 16 / 9, *, active_area=None) -> Viewfinder | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    try:
        call = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-filter_threads",
                "2",
                *_input(path),
                "-map",
                "0:V:0",
                "-an",
                "-sn",
                "-vf",
                color.pipeline("fps=2", _active_crop_filter(active_area), "scale=768:432", color.normalize(path), "format=gray"),
                "-c:v",
                "rawvideo",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=90,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if not call.stdout or len(call.stdout) % (768 * 432):
        return None
    high = np.frombuffer(call.stdout, np.uint8).reshape(-1, 432, 768)
    low = np.stack([cv2.resize(im, (384,216), interpolation=cv2.INTER_AREA) for im in high])
    layout = viewfinder_geometry(low, aspect)
    if layout is None:
        return None
    key, score = typography.fit_video(high, layout)
    if layout.standalone_rec and key is None:
        return None
    return replace(layout, face=key, face_score=score)


_BUNDLED_FONT = Path(__file__).with_name("personal_assets") / "ArchivoBlack-Regular.ttf"


def viewfinder_font(custom_font: Path | None = None, face: str | None = None):
    from PIL import ImageFont

    try:
        if face and not custom_font:
            return typography.load(face)
        font = ImageFont.truetype(str(custom_font or _BUNDLED_FONT), 96)
    except OSError as exc:
        if custom_font:
            raise EditError(
                "Could not read that overlay font. Choose a valid TTF or OTF file."
            ) from exc
        raise EditError(
            "The bundled Archivo Black font is missing. Restore the editor assets."
        ) from exc
    return font


def render_viewfinder(
    layout: Viewfinder,
    label: str,
    width: int,
    height: int,
    path: Path,
    custom_font: Path | None = None,
    *,
    recording: bool = False,
) -> str:
    """Rebuild the label geometry and silhouette with freshly rendered type."""
    if recording:
        return _render_recording_overlay(layout, label, width, height, path, custom_font)

    from PIL import Image, ImageDraw

    font = viewfinder_font(custom_font, layout.face)
    font_name = " ".join(font.getname())
    overlay = np.zeros((height, width, 4), np.uint8)
    light = (250, 250, 250, 245)
    # Match cap-height without making the labels fill an inappropriate amount
    # of a portrait export adapted from a landscape reference.
    ratio = max(
        1.4,
        min(
            5.0, layout.left_width * layout.reference_aspect / max(0.008, layout.height)
        ),
    )
    cap = min(
        height,
        max(4, round(min(height * layout.height, width * layout.left_width / ratio))),
    )
    cy = round(layout.y * height)
    for value, x, right in [("REC", layout.left, False), (label, layout.right, True)]:
        if not value:
            continue
        box = font.getbbox(value)
        mask = Image.new("L", (max(1, box[2] - box[0]), max(1, box[3] - box[1])))
        ImageDraw.Draw(mask).text((-box[0], -box[1]), value, font=font, fill=255)
        mask = np.asarray(mask)
        if not custom_font and not layout.face:
            ink_delta = layout.ink_weight - float(np.mean(mask > 127))
            amount = min(3, max(0, round(abs(ink_delta) * mask.shape[0] / 5)))
            if amount:
                kernel = np.ones((2 * amount + 1, 2 * amount + 1), np.uint8)
                fn = cv2.dilate if ink_delta > 0 else cv2.erode
                mask = fn(mask, kernel)
        native = mask.shape[1] / max(1, mask.shape[0])
        reference_ratio = ratio
        if right:
            reference_ratio = max(
                1.4,
                min(
                    5.0,
                    layout.right_width
                    * layout.reference_aspect
                    / max(0.008, layout.height),
                ),
            )
        wanted_ratio = (
            native if custom_font else reference_ratio * max(1, len(value)) / 3
        )
        tw = max(2, round(min(width * 0.33, cap * wanted_ratio)))
        alpha = cv2.resize(mask, (tw, cap), interpolation=cv2.INTER_AREA)
        lx = min(width - tw, max(0, round(x * width) - (tw if right else 0)))
        ty = min(height - cap, max(0, cy - cap // 2))
        overlay[ty : ty + cap, lx : lx + tw, :3] = light[:3]
        overlay[ty : ty + cap, lx : lx + tw, 3] = (
            alpha.astype(np.uint16) * light[3] // 255
        ).astype(np.uint8)
    cy = round(layout.y * height)
    line = max(1, round(cap / 6))
    weight = max(1, round(cap / 10))
    for x, enabled, sign in [
        (layout.left, layout.left_marks, -1),
        (layout.right, layout.right_marks, 1),
    ]:
        if enabled:
            for step in (0.046, 0.061):
                px = round(width * (x + sign * step))
                cv2.line(
                    overlay,
                    (px - line, cy),
                    (px + line, cy),
                    light,
                    weight,
                    cv2.LINE_AA,
                )
                cv2.line(
                    overlay,
                    (px, cy - line),
                    (px, cy + line),
                    light,
                    weight,
                    cv2.LINE_AA,
                )
    if not cv2.imwrite(str(path), overlay):
        raise EditError("Could not save the synthesized viewfinder overlay.")
    return font_name


def _render_recording_overlay(layout, label, width, height, path, custom_font):
    """Draw constant recording marks; only the custom title is optional."""
    from PIL import Image, ImageDraw

    font = viewfinder_font(custom_font, layout.face)
    original_size = (width, height)
    if min(width, height) < 64:
        scale = 64 / min(width, height)
        width, height = round(width * scale), round(height * scale)
    overlay = np.zeros((height, width, 4), np.uint8)
    light = (250, 250, 250, 245)
    ratio = min(5.0, max(1.4, layout.left_width * layout.reference_aspect / max(0.008, layout.height)))
    cap = max(5, min(round(height * layout.height), round(width * 0.07)))
    cy = min(height - cap, max(cap, round(layout.y * height)))
    arm = max(1, round(cap * 0.20))
    gap = max(arm * 2 + 1, round(width * 0.016))
    margin = max(arm + 1, round(width * 0.04))
    # Keep the marks and dot inside the visible area even on a narrow export.
    left = max(margin + 2 * gap, round(layout.left * width))
    left = min(left, round(width * 0.32))
    right = min(width - margin - 2 * gap, round(layout.right * width))
    right = max(right, round(width * 0.68))

    def draw_text(value, x, max_width, *, align_right=False, wanted_ratio=None):
        box = font.getbbox(value)
        if box[2] <= box[0] or box[3] <= box[1]:
            return 0
        mask = Image.new("L", (box[2] - box[0], box[3] - box[1]))
        ImageDraw.Draw(mask).text((-box[0], -box[1]), value, font=font, fill=255)
        mask = np.asarray(mask)
        if not custom_font and not layout.face:
            ink_delta = layout.ink_weight - float(np.mean(mask > 127))
            amount = min(3, max(0, round(abs(ink_delta) * mask.shape[0] / 5)))
            if amount:
                kernel = np.ones((2 * amount + 1, 2 * amount + 1), np.uint8)
                mask = (cv2.dilate if ink_delta > 0 else cv2.erode)(mask, kernel)
        desired = wanted_ratio or mask.shape[1] / mask.shape[0]
        text_height = min(cap, max(2, int(max_width / desired)))
        tw = max(1, min(max_width, round(text_height * desired)))
        alpha = cv2.resize(mask, (tw, text_height), interpolation=cv2.INTER_AREA)
        lx = x - tw if align_right else x
        ty = cy - text_height // 2
        overlay[ty : ty + text_height, lx : lx + tw, :3] = light[:3]
        overlay[ty : ty + text_height, lx : lx + tw, 3] = (
            alpha.astype(np.uint16) * light[3] // 255
        ).astype(np.uint8)
        return tw

    rec_width = draw_text("REC", left, max(1, round(width * 0.23)), wanted_ratio=ratio if not custom_font else None)
    radius = max(2, round(cap * 0.26))
    dot = left + rec_width + radius + gap // 2
    cv2.circle(overlay, (dot, cy), radius, (45, 45, 245, 255), -1, cv2.LINE_AA)
    if label.strip():
        room = right - max(dot + radius + gap, round(width * 0.46))
        if room > 1:
            desired = None
            if layout.face and not custom_font:
                target = typography.mask_for(font, label)
                rec = typography.mask_for(font, "REC")
                width_factor = np.clip(ratio / (rec.shape[1] / rec.shape[0]), .85, 1.48)
                desired = target.shape[1] / target.shape[0] * width_factor
            draw_text(label, right, room, align_right=True, wanted_ratio=desired)
    weight = max(1, round(cap * 0.09))
    for x in (left - 2 * gap, left - gap, right + gap, right + 2 * gap):
        cv2.line(overlay, (x - arm, cy), (x + arm, cy), light, weight, cv2.LINE_AA)
        cv2.line(overlay, (x, cy - arm), (x, cy + arm), light, weight, cv2.LINE_AA)
    if (width, height) != original_size:
        overlay = cv2.resize(overlay, original_size, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), overlay):
        raise EditError("Could not save the recording overlay.")
    return " ".join(font.getname())
