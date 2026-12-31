"""Local, deterministic reference matching using FFmpeg. No cloud calls."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from . import personal_cadence as cadence
from . import personal_color as color

DEFAULT_VISION_MODEL = "gemma3:4b"
VISION_MODELS = ("gemma3:4b", "gemma3:12b", "gemma3:27b")
FPS = 30
MAX_REFERENCE_SEC = 180
MAX_REFERENCES = 4
MAX_OUTPUT_SEC = 180
AUTO_MAX_SEC = 60
DURATION_MODES = ("auto", "custom", "match", "full_trip")
FRAME_SHAPES = ("footage", "reference", "portrait", "landscape", "square")
MAX_SOURCE_SEC = 1800
MAX_CLIPS = 160
PREFERRED_RENDER_CLIPS = 24
MAX_SHOTS = 220
MIN_SHOT_FRAMES = 7  # avoid single-frame detection noise
FULL_TRIP_MIN_FRAMES = 3  # preserve genuine short recorded inserts when requested
MEDIA_FORMATS = "mov,matroska,avi,mpegts,mxf"


class EditError(Exception):
    """An input, tool, or rendering error that can be shown in the editor."""


@dataclass(frozen=True)
class Media:
    path: Path
    duration: float
    width: int
    height: int
    audio: bool
    capture_time: str | None = None


def _run(tool: str, *args: str, timeout: int = 180, cwd: Path | None = None) -> str:
    exe = shutil.which(tool)
    if exe is None:
        raise EditError(f"Install FFmpeg (including {tool}) and restart the editor.")
    try:
        result = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            cwd=cwd,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise EditError(
            "Video processing timed out. Try shorter or smaller clips."
        ) from exc
    except OSError as exc:
        raise EditError(f"Could not run {tool}.") from exc
    if result.returncode:
        raise EditError(
            f"{tool} could not process the media. Check that it opens locally."
        ) from RuntimeError(result.stderr[-1500:])
    return result.stdout


def _input(path: Path) -> list[str]:
    return [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        MEDIA_FORMATS,
        "-i",
        str(path.resolve()),
    ]


def _ff(*args: str, cwd: Path | None = None, timeout: int = 180) -> str:
    return _run(
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-filter_threads",
        "2",
        "-y",
        *args,
        cwd=cwd,
        timeout=timeout,
    )


def _probe(path: Path) -> Media:
    if not path.is_file():
        raise EditError(f"Video file not found: {path.name}")
    try:
        data = json.loads(
            _run(
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                *_input(path),
            )
        )
        streams = data["streams"]
        video = next(
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic")
        )
        # FFmpeg filters select V:0 (first real video), not album art.
        raw_duration = video.get("duration")
        if raw_duration in (None, "N/A"):
            raw_duration = data["format"]["duration"]
        duration = float(raw_duration)
        width, height = int(video["width"]), int(video["height"])
        if not math.isfinite(duration) or not 0 < duration <= MAX_SOURCE_SEC:
            raise EditError(f"{path.name}: use a video between 0 and 30 minutes.")
        if not 1 <= width <= 8192 or not 1 <= height <= 8192:
            raise EditError(f"{path.name}: video dimensions are unsupported.")
        sar = video.get("sample_aspect_ratio", "1:1")
        if re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", sar):
            left, right = map(int, sar.split(":"))
            width = min(8192, max(1, round(width * left / right)))
        rotation = next(
            (
                d.get("rotation", 0)
                for d in video.get("side_data_list", [])
                if "rotation" in d
            ),
            0,
        )
        if abs(rotation) % 180 == 90:
            width, height = height, width
        if any(
            isinstance(info, dict) and str(info.get("dv_profile")) == "5"
            for info in video.get("side_data_list", [])
        ):
            raise EditError("Dolby Vision Profile 5 has no compatible HDR base layer. Export an SDR copy first.")
        color.remember(path, video)
        return Media(
            path,
            duration,
            width,
            height,
            any(s["codec_type"] == "audio" for s in streams),
            data.get("format", {}).get("tags", {}).get("creation_time")
            or video.get("tags", {}).get("creation_time"),
        )
    except (KeyError, StopIteration, ValueError, TypeError) as exc:
        raise EditError(f"{path.name}: could not read a usable video stream.") from exc


def _reference_shots(duration: float, cut_times: list[float]) -> list[int]:
    end = round(duration * FPS)
    if end < MIN_SHOT_FRAMES:
        raise EditError("The reference needs at least a quarter second of video.")
    cuts = [0]
    for frame in sorted({round(t * FPS) for t in cut_times if math.isfinite(t)}):
        if frame - cuts[-1] >= MIN_SHOT_FRAMES and end - frame >= MIN_SHOT_FRAMES:
            cuts.append(frame)
    if len(cuts) > MAX_SHOTS:
        raise EditError(
            f"Too many cuts detected. Use a reference with at most {MAX_SHOTS} shots."
        )
    return [stop - start for start, stop in zip(cuts, cuts[1:] + [end])]


def _active_crop_filter(area) -> str:
    if area is None:
        return ""
    left, top, right, bottom = area
    return (
        f"crop=w=trunc(iw*{right-left:.6f}/2)*2:h=trunc(ih*{bottom-top:.6f}/2)*2:"
        f"x=trunc(iw*{left:.6f}/2)*2:y=trunc(ih*{top:.6f}/2)*2"
    )


def _detect_cuts(path: Path, sensitivity: float, *, active_area=None) -> list[float]:
    # Use only real video, normalized timestamps and fixed-size frames for analysis.
    output = _ff(
        *_input(path),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-vf",
        color.pipeline(
            _active_crop_filter(active_area), "scale=192:-2", color.normalize(path),
            f"setpts=PTS-STARTPTS,select='gt(scene,{sensitivity:.3f})',metadata=print:file=-",
        ),
        "-f",
        "null",
        "-",
    )
    return [float(t) for t in re.findall(r"pts_time:([-+\deE.]+)", output)]


def _allocate(
    lengths: list[int], capacities: list[int], mismatch: list[list[float]] | None = None
) -> list[tuple[int, int]]:
    """Allocate whole shots without looping or using source frames twice."""
    if sum(capacities) < sum(lengths):
        raise EditError(
            "Not enough footage to match the reference duration without repeating it."
        )
    # Place the hardest (longest) shots first, with a second packing strategy
    # if balancing across sources leaves unusable scraps.
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    for balance in (True, False):
        left = capacities.copy()
        assignments = [-1] * len(lengths)
        clips_used = [0] * len(left)
        for slot in order:
            frames = lengths[slot]
            choices = [i for i, available in enumerate(left) if available >= frames]
            if not choices:
                break
            neighbors = (
                assignments[slot - 1] if slot else -1,
                assignments[slot + 1] if slot + 1 < len(lengths) else -1,
            )
            if balance:
                source = min(
                    choices,
                    key=lambda i: (
                        i in neighbors,
                        (mismatch[slot][i] if mismatch else 0.0) + clips_used[i] * 0.20,
                        left[i],
                        i,
                    ),
                )
            else:
                source = min(choices, key=lambda i: (left[i], i in neighbors, i))
            assignments[slot] = source
            clips_used[source] += 1
            left[source] -= frames
        else:
            next_frame = [0] * len(left)
            spare = left
            # Sample farther apart when there is spare footage. With just enough
            # material we still make every source frame available exactly once.
            gaps = [
                spare[i] // max(1, clips_used[i]) if clips_used[i] > 1 else 0
                for i in range(len(left))
            ]
            result = []
            for source, frames in zip(assignments, lengths):
                result.append((source, next_frame[source]))
                next_frame[source] += frames + gaps[source]
            return result
    raise EditError("Add a longer continuous clip for the reference’s longer shots.")


def _source_boundaries(sources: list[Media], capacities: list[int]) -> list[list[int]]:
    """Find safe source windows, capping extra analysis on long or large jobs."""
    result = []
    budget = 48 * FPS
    for media, frames in zip(sources, capacities):
        marks = []
        if 2 * FPS <= frames <= min(24 * FPS, budget):
            budget -= frames
            try:
                detected = _detect_cuts(media.path, 0.42)
            except EditError:
                # The window sampler still inspects these clips locally.
                detected = []
            marks = sorted({
                round(t * FPS) for t in detected
                if math.isfinite(t) and 0 < round(t * FPS) < frames
            })
        result.append(marks)
    return result


def _continuous_assignments(lengths, capacities, mismatch, boundaries):
    """Try to place every selected shot wholly inside a source scene."""
    if not any(boundaries):
        return None
    scenes = [
        (source, a, b - a)
        for source, (frames, cuts) in enumerate(zip(capacities, boundaries))
        for a, b in zip([0, *cuts], [*cuts, frames])
        if b - a >= MIN_SHOT_FRAMES
    ]
    try:
        picks = _allocate(
            lengths, [size for _, _, size in scenes],
            [[row[src] for src, _, _ in scenes] for row in mismatch],
        )
    except EditError:
        return None
    return [(scenes[i][0], scenes[i][1] + offset) for i, offset in picks]


def _validate_duration(mode: str, seconds: float | None) -> None:
    if mode not in DURATION_MODES:
        raise EditError("Choose full trip, automatic, custom, or match reference length.")
    if mode == "custom":
        if type(seconds) not in (float, int) or not 0.25 <= seconds <= MAX_OUTPUT_SEC:
            raise EditError(
                f"Enter a target duration between 0.25 and {MAX_OUTPUT_SEC} seconds."
            )
    elif seconds is not None:
        raise EditError("A target duration is only used in custom mode.")


def _target_frames(
    mode: str, seconds: float | None, reference: int, capacities: list[int]
) -> int:
    _validate_duration(mode, seconds)
    available = sum(n for n in capacities if n >= MIN_SHOT_FRAMES)
    if mode == "match":
        return reference
    if mode == "custom":
        target = round(seconds * FPS)
        if target > available:
            raise EditError(
                f"The {target / FPS:.2f}s target needs more footage. "
                f"Usable footage totals {available / FPS:.2f}s; shots are not looped."
            )
        return target
    if available < MIN_SHOT_FRAMES:
        raise EditError(
            "Add at least one footage clip with a quarter second of usable video."
        )
    return min(
        AUTO_MAX_SEC * FPS, available, max(MIN_SHOT_FRAMES, (available * 2) // 3)
    )


def _allocate_cadence(
    reference_lengths: list[int], total: int, count: int, reference_ids: list[int] | None = None,
    emphasis: list[cadence.Emphasis] | None = None,
) -> tuple[list[int], list[int]]:
    """Sample a shorter style sequence or repeat the rhythm for a longer edit."""
    n = len(reference_lengths)
    if total == sum(reference_lengths) and count == n:
        return list(range(n)), reference_lengths.copy()
    if count < n and emphasis is not None:
        indices = cadence.sample(count, emphasis)
    elif count <= n:
        indices = [round(i * (n - 1) / max(1, count - 1)) for i in range(count)]
    else:
        indices = [i % n for i in range(count)]
    if reference_ids and count < n and count >= len(set(reference_ids)):
        coverage = Counter(reference_ids[i] for i in indices)
        for missing in sorted(set(reference_ids) - coverage.keys()):
            # A short edit should still take at least one cue from each ref
            # if the target provides enough shot slots to do so.
            _, slot, beat = min(
                (
                    cadence.selection_cost(indices, slot, j, emphasis)
                    if emphasis is not None else abs(i - j), slot, j
                )
                for j, owner in enumerate(reference_ids) if owner == missing
                for slot, i in enumerate(indices) if coverage[reference_ids[i]] > 1
            )
            coverage[reference_ids[indices[slot]]] -= 1
            coverage[missing] += 1
            indices[slot] = beat
        indices.sort()
    weights = [reference_lengths[i] for i in indices]
    lengths = [0] * count
    active = set(range(count))
    available, weight_sum = total, sum(weights)
    # Freeze any sub-minimum slots before proportionally scaling the rest.
    while active:
        short = {
            i for i in active if available * weights[i] < MIN_SHOT_FRAMES * weight_sum
        }
        if not short:
            break
        for i in short:
            lengths[i] = MIN_SHOT_FRAMES
            available -= MIN_SHOT_FRAMES
            weight_sum -= weights[i]
        active -= short
    for i in active:
        lengths[i] = available * weights[i] // weight_sum
    remainder = total - sum(lengths)
    for i in sorted(
        active, key=lambda i: (-((available * weights[i]) % weight_sum), i)
    )[:remainder]:
        lengths[i] += 1
    return indices, lengths


def _adapt_plan(
    mode, requested, reference_lengths, capacities, reference_mismatch, reference_ids=None, emphasis=None,
):
    reference_total = sum(reference_lengths)
    target = _target_frames(mode, requested, reference_total, capacities)
    if mode == "match":
        return (
            target,
            list(range(len(reference_lengths))),
            reference_lengths.copy(),
            _allocate(reference_lengths, capacities, reference_mismatch),
        )
    max_count = min(MAX_SHOTS, target // MIN_SHOT_FRAMES)
    count = min(
        max_count, max(1, round(target * len(reference_lengths) / reference_total))
    )
    while True:
        # If retaining a long or accented shot won't fit the available clips,
        # retry the same cut count without the preference before adding cuts.
        for preference in (emphasis, None) if emphasis is not None and count < len(reference_lengths) else (None,):
            indices, lengths = _allocate_cadence(
                reference_lengths, target, count, reference_ids, preference
            )
            try:
                assignments = _allocate(
                    lengths, capacities, [reference_mismatch[i] for i in indices]
                )
                return target, indices, lengths, assignments
            except EditError:
                pass
        if count == max_count:
            raise EditError(
                "This target does not fit the continuous footage available. Add longer clips or choose a shorter target."
            )
        count = min(max_count, count + max(1, count // 4))


def _dimensions(media: Media) -> tuple[int, int]:
    # Cap vertical, landscape and unusually wide formats to a sane 1080p pixel budget.
    w, h = media.width, media.height
    factor = min(1920 / max(w, h), math.sqrt(1080 * 1920 / (w * h)), 1.0)
    return max(2, round(w * factor / 2) * 2), max(2, round(h * factor / 2) * 2)


def _video_filter(
    media: Media,
    width: int,
    height: int,
    frames: int,
    framing: str,
    grade: str = "",
    motion: str = "",
    crop: tuple[float, float] = (0.5, 0.5),
    retime: str = "",
) -> str:
    if framing == "fit":
        framing_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )
    else:
        framing_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:"
            f"force_divisible_by=2,crop={width}:{height}:(iw-ow)*{crop[0]:.3f}:(ih-oh)*{crop[1]:.3f}"
        )
    filters = [
        f"scale={max(2, (media.width // 2) * 2)}:{max(2, (media.height // 2) * 2)}",
        "setsar=1",
        color.normalize(media.path) if color.camera_lut_applied(media.path) else "",
        framing_filter,
        "" if color.camera_lut_applied(media.path) else color.normalize(media.path),
        f"fps={FPS}:start_time=0:round=near",
    ]
    if retime:
        filters.append(retime)
    if motion:
        filters.extend(["setsar=1", motion])
    if grade:
        filters.extend(["format=gbrp", grade])
    filters.extend(
        [
            "tpad=stop_mode=clone:stop_duration=0.25",
            f"trim=end_frame={frames}",
            "setpts=PTS-STARTPTS",
            "scale=out_color_matrix=bt709:out_range=tv",
            "format=yuv420p",
        ]
    )
    # The concat stream is later decoded under a frame-counted overlay filter.
    # Constant output color metadata prevents FFmpeg from rebuilding that filter
    # when adjoining phone clips disagree about pixel tags.
    filters.append(
        "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    return color.pipeline(*filters)


def _shot_audio(media: Media, start: int, frames: int, dest: Path) -> None:
    samples = frames * (48000 // FPS)
    if media.audio:
        source = ["-ss", f"{start / FPS:.6f}", *_input(media.path), "-map", "0:a:0"]
    else:
        source = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    _ff(
        *source,
        "-vn",
        "-sn",
        "-af",
        f"aresample=48000:async=1:first_pts=0,apad,atrim=end_sample={samples}",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(dest),
    )


def valid_overlay_text(value) -> bool:
    return (
        isinstance(value, str) and len(value) <= 48
        and not any(unicodedata.category(char).startswith("C") or char in "\u2028\u2029" for char in value)
    )


def _frame_count(path: Path) -> int | None:
    """Read the field, not a CSV row that can end with an HDR side-data column."""
    for count_args, field in (((), "nb_frames"), (("-count_frames",), "nb_read_frames")):
        out = _run(
            "ffprobe", "-v", "error", "-select_streams", "V:0",
            *count_args, "-show_entries", f"stream={field}", "-of", "json", *_input(path),
        )
        try:
            value = json.loads(out)["streams"][0][field]
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                number = int(value)
                if number >= 0:
                    return number
        except (ValueError, KeyError, IndexError, TypeError):
            continue
    return None


@color.job_color
def create_edit(
    reference: Path | list[Path],
    footage: list[Path],
    output: Path,
    *,
    soundtrack: str = "original",
    sensitivity: float = 0.30,
    framing: str = "fill",
    color_match: bool = True,
    auto_review: bool = False,
    design_match: bool = True,
    viewfinder_label: str = "CLIP",
    ai_planning: bool = False,
    story_note: str = "",
    vision_model: str = DEFAULT_VISION_MODEL,
    duration_mode: str = "match",
    duration_seconds: float | None = None,
    frame_shape: str = "reference",
    font_path: Path | None = None,
    recording_overlay: bool = False,
    overlay_mode: str = "recording",
    editorial_subtitle: str = "",
    camera_lut_path: Path | None = None,
    camera_lut_matrix: str = "bt2020",
    camera_lut_range: str = "tv",
) -> dict:
    """Analyze the reference style and render an approximation from original footage."""
    if type(auto_review) is not bool:
        raise EditError("Invalid automatic review setting.")
    if not 1 <= len(footage) <= MAX_CLIPS:
        raise EditError(f"Choose 1 to {MAX_CLIPS} footage clips.")
    if soundtrack not in {"original", "silent", "reference"}:
        raise EditError("Choose original, silent, or reference audio.")
    if framing not in {"fill", "fit"} or not 0.12 <= sensitivity <= 0.65:
        raise EditError("Invalid framing or cut sensitivity.")
    if frame_shape not in FRAME_SHAPES:
        raise EditError("Choose a supported frame shape.")
    if not valid_overlay_text(viewfinder_label):
        raise EditError("Use a single overlay text line of up to 48 characters.")
    if overlay_mode not in ("recording", "editorial") or not valid_overlay_text(editorial_subtitle):
        raise EditError("Choose a valid title mode and a subtitle up to 48 characters.")
    viewfinder_label = viewfinder_label.strip()
    editorial_subtitle = editorial_subtitle.strip()
    editorial = design_match and overlay_mode == "editorial" and bool(viewfinder_label or editorial_subtitle)
    references = [reference] if isinstance(reference, Path) else list(reference)
    if not 1 <= len(references) <= MAX_REFERENCES:
        raise EditError(f"Choose 1 to {MAX_REFERENCES} reference videos.")
    if output.suffix.lower() != ".mp4":
        raise EditError("The output filename must end in .mp4.")
    if output.resolve() in {p.resolve() for p in [*references, *footage]}:
        raise EditError("The output cannot overwrite an input video.")
    if output.exists():
        raise EditError("The output already exists. Choose a new filename.")
    _validate_duration(duration_mode, duration_seconds)
    full_trip = duration_mode == "full_trip"
    if full_trip:
        # Do not alter the source framing to mimic a landscape reference.
        frame_shape, framing = "footage", "fit"
    refs = [_probe(path) for path in references]
    ref = refs[0]  # A single, explicit source for legacy shape/audio settings.
    if soundtrack == "reference" and not ref.audio:
        raise EditError(
            "The first reference has no soundtrack. Choose original audio or mute."
        )
    large_batch = len(footage) > PREFERRED_RENDER_CLIPS or full_trip
    sources = []
    source_numbers = []
    skipped_sources = []
    for number, path in enumerate(footage, 1):
        try:
            media = _probe(path)
        except EditError:
            if not large_batch:
                raise
            skipped_sources.append({"source": number, "reason": "unreadable_media"})
            continue
        sources.append(media)
        source_numbers.append(number)
    if not sources:
        raise EditError("No usable footage could be read from this batch.")
    lut_size = None
    if camera_lut_path:
        from .personal_lut import LUTError
        if "lut3d" not in _run("ffmpeg", "-hide_banner", "-filters"):
            raise EditError("This FFmpeg build lacks lut3d.")
        try:
            lut_size = color.install_camera_lut(camera_lut_path, footage, references,
                                                 camera_lut_matrix, camera_lut_range)
        except LUTError as exc:
            raise EditError(str(exc)) from exc
    if color.normalized_inputs() and color.missing_filters(_run("ffmpeg", "-hide_banner", "-filters")):
        raise EditError(
            "This FFmpeg build cannot convert HDR clips. Install FFmpeg with zscale and tonemap, "
            "or select an SDR copy."
        )
    try:
        from . import personal_direction as direction
        from . import personal_filmcraft as filmcraft
        from . import personal_flash as flash
        from . import personal_look as look
        from . import personal_motion_fx as motion_fx
        from . import personal_references
        from . import personal_rhythm as rhythm
        from . import personal_style as style
    except ImportError as exc:
        raise EditError(
            "Install requirements-personal.txt to enable the local style analysis."
        ) from exc
    analysis = personal_references.analyze(refs, sensitivity, _detect_cuts)
    pixels = analysis.pixels
    reference_total = len(pixels)
    ref_starts = [0]
    for media in refs[:-1]:
        ref_starts.append(ref_starts[-1] + round(media.duration * FPS))
    reference_ranges = [beat.span for beat in analysis.beats]
    reference_lengths = [beat.length for beat in analysis.beats]
    ref_aspects = [
        media.width * (area[2] - area[0]) / (media.height * (area[3] - area[1]))
        if area else media.width / media.height
        for media, area in zip(refs, analysis.active_areas)
    ]
    viewfinder = None
    typography_reference = None
    if design_match:
        if font_path:
            style.viewfinder_font(font_path)
        for i, media in enumerate(refs):
            area = analysis.active_areas[i]
            viewfinder = (
                style.detect_viewfinder(media.path, ref_aspects[i], active_area=area)
                if area else style.detect_viewfinder(media.path, ref_aspects[i])
            )
            if viewfinder is not None:
                typography_reference = i + 1
                break
        if recording_overlay and viewfinder is None:
            viewfinder = style.Viewfinder(0.135, 0.865, 0.12, 0.034, True, True)
    shape_presets = {
        "portrait": (1080, 1920),
        "landscape": (1920, 1080),
        "square": (1080, 1080),
    }
    if frame_shape in shape_presets:
        width, height = shape_presets[frame_shape]
    else:
        width, height = _dimensions(sources[0] if frame_shape == "footage" else ref)
    reference_cues = [
        direction.describe(pixels[a:b], ref_aspects[beat.reference])
        for beat, (a, b) in zip(analysis.beats, reference_ranges)
    ]
    reference_visuals = [style.describe(pixels[a:b]) for a, b in reference_ranges]
    batch_report = {
        "uploaded": len(footage), "screened": 0,
        "shortlisted": len(sources), "selected_source_numbers": list(source_numbers),
        "skipped": skipped_sources,
    }
    if large_batch:
        from . import personal_batch

        candidates = []
        for i, media in enumerate(sources):
            capacity = math.floor(media.duration * FPS + 1e-6)
            if capacity < (FULL_TRIP_MIN_FRAMES if full_trip else MIN_SHOT_FRAMES):
                skipped_sources.append({"source": source_numbers[i], "reason": "too_short"})
                continue
            try:
                try:
                    sample = style.decode(media.path, min(2.0, media.duration * 0.25),
                                          min(3, capacity))
                except EditError:
                    if not full_trip:
                        raise
                    sample = style.decode(media.path, 0, min(3, capacity))
                score = personal_batch.quality_score(sample)
            except (EditError, ValueError):
                skipped_sources.append({"source": source_numbers[i], "reason": "frame_screen_failed"})
                continue
            candidates.append(personal_batch.Candidate(i, capacity, score))
        if not candidates:
            raise EditError("None of the uploaded clips passed the batch frame check.")
        if full_trip:
            selected = [c.index for c in candidates]
        else:
            available = [c.frames for c in candidates]
            required = _target_frames(duration_mode, duration_seconds, reference_total, available)
            # Auto duration depends on all usable source time.
            if duration_mode == "auto":
                required = min(sum(available), math.ceil(AUTO_MAX_SEC * FPS * 1.5))
            longest = max(reference_lengths) if duration_mode == "match" else 0
            selected = personal_batch.choose_pool(candidates, PREFERRED_RENDER_CLIPS,
                                                  required, longest)
        sources = [sources[i] for i in selected]
        source_numbers = [source_numbers[i] for i in selected]
        batch_report.update(screened=len(candidates), shortlisted=len(selected),
                            selected_source_numbers=list(source_numbers))
    source_visuals = [] if full_trip else [
        style.describe(
            style.decode(
                m.path,
                min(2.0, m.duration * 0.18),
                max(1, min(25, round(m.duration * FPS * 0.75))),
            )
        )
        for m in sources
    ]
    mismatch = [
        [
            abs(math.log1p(v.activity) - math.log1p(o.activity))
            + abs(math.log1p(v.detail) - math.log1p(o.detail)) * 0.5
            for o in source_visuals
        ]
        for v in reference_visuals
    ]
    capacities = [math.floor(m.duration * FPS + 1e-6) for m in sources]
    emphasis = cadence.measure_emphasis(analysis.beats, analysis.flashes, reference_cues)
    coverage = None
    trip_chapters = None
    trip_order = None
    if full_trip:
        from . import personal_trip as trip
        ordered, trip_order, trip_chapters = trip.capture_order(sources)
        style_indices, lengths = trip.trip_lengths([capacities[i] for i in ordered], reference_lengths)
        total = sum(lengths)
        # Keep source identity fixed and sample visually coherent windows.
        boundaries = _source_boundaries(sources, capacities)
        assignments = [(src, trip.choose_window(sources[src], capacities[src], n,
                         boundaries[src], reference_cues[beat]))
                       for src, n, beat in zip(ordered, lengths, style_indices)]
        coverage = trip.assert_coverage(source_numbers, assignments, lengths, capacities,
                                        len(footage), skipped_sources)
    else:
        total, style_indices, lengths, assignments = _adapt_plan(
            duration_mode, duration_seconds, reference_lengths, capacities, mismatch,
            [beat.reference for beat in analysis.beats], emphasis,
        )
    audio_rhythm = {"status": "off", "adjusted_cuts": 0}
    # Do not change timings unless the reference soundtrack is explicitly
    # selected and the original cuts demonstrate consistent sync to it.
    if soundtrack == "reference" and duration_mode != "match" and not full_trip and len(lengths) > 1:
        audio_end = round(ref.duration * FPS)
        onsets = rhythm.read_onsets(ref.path, ref.duration, FPS)
        original_cuts = sorted(
            beat.span[0] for beat in analysis.beats if beat.reference == 0 and beat.span[0]
        )
        if not rhythm.supported(original_cuts, onsets, audio_end):
            audio_rhythm["status"] = "no_clear_sync"
        else:
            adjusted = rhythm.snap_cuts(lengths, onsets, MIN_SHOT_FRAMES, audio_end)
            audio_rhythm["status"] = "reference_sync"
            if adjusted != lengths:
                try:
                    paced = _allocate(adjusted, capacities, [mismatch[i] for i in style_indices])
                except EditError:
                    # A soundtrack cue is optional; footage fitting is not.
                    audio_rhythm["status"] = "kept_original_timing"
                else:
                    old_cut = new_cut = 0
                    for before, after in zip(lengths[:-1], adjusted[:-1]):
                        old_cut += before
                        new_cut += after
                        audio_rhythm["adjusted_cuts"] += int(old_cut != new_cut)
                    lengths, assignments = adjusted, paced
    style_ranges = [reference_ranges[i] for i in style_indices]
    timeline_cues = [reference_cues[i] for i in style_indices]
    baseline_assignments = assignments
    if not full_trip:
        boundaries = _source_boundaries(sources, capacities)
        clean_plan = _continuous_assignments(
            lengths, capacities, [mismatch[i] for i in style_indices], boundaries
        )
        assignments = direction.choose_shots(
            timeline_cues, sources, capacities, lengths,
            clean_plan if clean_plan is not None else baseline_assignments,
            boundaries=boundaries, lock_scenes=clean_plan is not None,
        )
    direction_changes = sum(a != b for a, b in zip(assignments, baseline_assignments))
    events = []
    frame = 0
    for slot, (style_index, frames) in enumerate(zip(style_indices, lengths)):
        if slot:
            previous_index = style_indices[slot - 1]
            beat = analysis.beats[style_index]
            previous = analysis.beats[previous_index]
            event = beat.incoming
            needs_pair = event is not None and event.kind in {
                "dissolve", "directional_wipe", "radial_iris", "whip_blur", "cross_zoom", "dip_to_black",
            }
            if (
                event is None
                or beat.reference != previous.reference
                or (full_trip and trip_chapters[slot] != trip_chapters[slot - 1])
                or (full_trip and min(frames, lengths[slot - 1]) < MIN_SHOT_FRAMES)
                or (needs_pair and previous_index != style_index - 1)
            ):
                events.append(style.Transition(frame, "hard_cut"))
            else:
                prior = lengths[slot - 1] / previous.length
                current = frames / beat.length
                if previous_index == style_index - 1 and prior == current == 1:
                    events.append(replace(event, frame=frame))
                else:
                    events.append(replace(
                        event, frame=frame,
                        before=max(1, min(11, round(event.before * prior))) if event.before else 0,
                        after=max(1, min(12, round(event.after * current))) if event.after else 0,
                    ))
        frame += frames
    windows = style.ranges(events, total)
    source_flashes = analysis.flashes
    next_beats = {(beat.reference, beat.span[0]): beat for beat in analysis.beats}
    planning = {
        "status": "off", "model": None, "selected_shots": 0, "changed_shots": 0, "note": ""
    }
    ai_reasons = {}
    if ai_planning and full_trip:
        planning["status"] = "fallback"
        planning["note"] = "Coverage-first mode uses chronological local window selection; unconstrained AI source replacement is disabled."
    elif ai_planning:
        from .personal_vision import make_plan

        plan = make_plan(
            pixels,
            ref,
            sources,
            style_ranges,
            lengths,
            assignments,
            capacities,
            story_note.strip()[:480],
            vision_model,
            reference_aspects=[ref_aspects[analysis.beats[i].reference] for i in style_indices],
        )
        def source_crossings(picks):
            return sum(
                start < cut < start + n
                for (src, start), n in zip(picks, lengths)
                for cut in boundaries[src]
            )

        if source_crossings(plan.assignments) > source_crossings(assignments):
            planning = {
                "status": "fallback", "model": plan.model, "selected_shots": 0,
                "changed_shots": 0, "note": "Model choices introduced extra cuts inside source shots.",
            }
        else:
            changed_shots = sum(a != b for a, b in zip(plan.assignments, assignments))
            assignments = plan.assignments
            ai_reasons = plan.reasons
            planning = {
                "status": (
                    "ai"
                    if len(ai_reasons) == len(lengths)
                    else "mixed" if ai_reasons else "fallback"
                ),
                "model": plan.model,
                "selected_shots": len(ai_reasons),
                "changed_shots": changed_shots,
                "note": plan.issue,
            }
    shot_report = []
    review_attempts = 0
    final_review = None
    if auto_review:
        from . import personal_review as review
    typeface = None
    pulse_looks = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".render-", dir=output.parent) as tmp:
        work = Path(tmp)
        chunks: list[str] = []
        audio_chunks: list[Path] = []
        ref_t = 0
        for i, ((source, start), frames) in enumerate(zip(assignments, lengths)):
            m = sources[source]
            duration = frames / FPS
            a, b = style_ranges[i]
            ref_pixels = pixels[a:b]
            for ref_frame, strength in source_flashes.items():
                if a <= ref_frame < b and not (full_trip and frames < MIN_SHOT_FRAMES):
                    moment = ref_t + min(frames - 1, (ref_frame - a) * frames // (b - a))
                    observed = flash.measure(pixels, ref_frame, strength)
                    if observed and (moment not in pulse_looks or pulse_looks[moment].strength < strength):
                        pulse_looks[moment] = observed
            # Keep the decoded source working set bounded. Motion is scored on
            # contiguous frames rather than widely separated stills.
            source_pixels = style.decode(m.path, start / FPS, min(frames, 36))
            wanted_motion = style.measure_motion(ref_pixels)
            existing_motion = style.measure_motion(source_pixels)

            scale_motion = min(2, frames / len(source_pixels))

            def difference(wanted, existing, scale=scale_motion):
                if not wanted:
                    return 0.0
                residual = wanted - existing * scale
                return (
                    residual
                    if residual * wanted > 0 and abs(residual) >= 0.025
                    else 0.0
                )

            correction = style.Motion(
                difference(wanted_motion.zoom, existing_motion.zoom),
                difference(wanted_motion.x, existing_motion.x),
                difference(wanted_motion.y, existing_motion.y),
            )
            camera_keys = []
            timing_keys = []
            # Don't retime the video independently of retained dialogue/music.
            can_retime = (soundtrack != "original" or not m.audio) and not full_trip
            if (framing == "fill" or can_retime) and frames >= 8:
                ref_path = motion_fx.observe_path(style.gray(ref_pixels), style._flow)
                if ref_path is not None:
                    src_grey = style.gray(source_pixels)
                    src_path = motion_fx.observe_path(src_grey, style._flow)
                    if src_path is None and len(src_grey) >= 6:
                        import numpy as np
                        if float(np.mean(np.abs(np.diff(src_grey.astype(np.float32), axis=0)))) < 2.0:
                            src_path = (np.array([0.0,1.0]),np.zeros((2,3)))
                    if can_retime and len(source_pixels) >= frames-1:
                        timing_keys = motion_fx.time_remap(ref_path,src_path,frames)
                    if framing == "fill":
                        camera_keys = motion_fx.keyframes_from_paths(
                            ref_path,motion_fx.warped_path(src_path,timing_keys,frames),frames
                        )
            motion = (
                motion_fx.keyframed_filter(camera_keys,width,height,FPS)
                if camera_keys
                else style.motion_filter(correction, width, height, frames) if framing == "fill"
                else ""
            )
            shot_cue = direction.describe(source_pixels, m.width / m.height)
            reference_cue = timeline_cues[i]
            crop = direction.crop_anchor(
                reference_cue, shot_cue, m.width / m.height, width / height
            )
            beat = analysis.beats[style_indices[i]]
            next_beat = next_beats.get((beat.reference, b))
            filtered = look.stable_reference_pixels(
                pixels, a, b, source_flashes,
                incoming=beat.incoming.after if beat.incoming else 0,
                outgoing=next_beat.incoming.before if next_beat and next_beat.incoming else 0,
            )
            grade_src = (
                look.visible_pixels(source_pixels, m.width/m.height, width/height, crop)
                if framing == "fill" else source_pixels
            )
            computed_grade = (look.fit(filtered, grade_src, strength_limit=.65)
                              if full_trip else look.fit(filtered, grade_src)) if color_match else None
            fallback_grade = None
            if color_match and computed_grade is None:
                fallback_grade = (filmcraft.estimate_grade(filtered, grade_src, strength_limit=.65)
                                  if full_trip else filmcraft.estimate_grade(filtered, grade_src))
            grade = ""
            if computed_grade is not None or fallback_grade is not None:
                lut = work / f"grade-{i:03}.cube"
                if computed_grade is not None:
                    look.write_lut(computed_grade, lut)
                else:
                    filmcraft.write_grade_lut(fallback_grade, lut)
                grade = f"lut3d=file={lut.name}:interp=tetrahedral"
            vf = _video_filter(
                m,width,height,frames,framing,grade,motion,crop,
                retime=motion_fx.time_filter(timing_keys,FPS),
            )
            shot_report.append(
                {
                    "time": round(ref_t / FPS, 3),
                    "duration": round(duration, 3),
                    "output_start_frame": ref_t,
                    "output_frame_count": frames,
                    "source_start_frame": start,
                    "reference_start_frame": a - ref_starts[analysis.beats[style_indices[i]].reference],
                    "source": source_numbers[source],
                    "style_reference": analysis.beats[style_indices[i]].reference + 1,
                    "reference_time": round(
                        (a - ref_starts[analysis.beats[style_indices[i]].reference]) / FPS, 3
                    ),
                    "source_time": round(start / FPS, 3),
                    "timing_keyframes": [
                        {"source_frame": key.frame, "output_frame": round(key.output_frame,3)}
                        for key in timing_keys
                    ],
                    "camera_keyframes": [
                        {"frame": key.frame, "zoom": round(key.zoom,3),
                         "x": round(key.x,3), "y": round(key.y,3)}
                        for key in camera_keys
                    ],
                    "direction": {
                        "reference_framing": reference_cue.role,
                        "source_framing": shot_cue.role,
                        "reference_scale": round(reference_cue.scale, 2),
                        "source_scale": round(shot_cue.scale, 2),
                        "possible_cut_inside_source": bool(shot_cue.internal_jump) or any(
                            start < cut < start + frames for cut in boundaries[source]
                        ),
                        "reference_motion": list(
                            round(v, 3) for v in (wanted_motion.zoom, wanted_motion.x, wanted_motion.y)
                        ),
                    },
                    "selection": "local_vision" if i in ai_reasons else "rules",
                    "selection_reason": ai_reasons.get(i, ""),
                    "grade": (
                        "Reference tone curve and palette match"
                        if computed_grade is not None
                        else "FilmCraft tonal match" if fallback_grade is not None
                        else "No useful change" if color_match else "Off"
                    ),
                    "grade_curve": computed_grade.curve if computed_grade is not None else None,
                    "grade_fit": ({"before": round(computed_grade.before, 5), "after": round(computed_grade.after, 5)}
                                  if computed_grade is not None else None),
                    "motion": (
                        "Reference camera keyframes" if camera_keys else (
                            "Zoom and pan"
                            if correction.zoom and (correction.x or correction.y)
                            else "Zoom" if correction.zoom else "Pan"
                        )
                        if motion
                        else "None applied"
                    ),
                    "crop": (
                        [round(value, 3) for value in crop]
                        if framing == "fill"
                        else None
                    ),
                }
            )
            video = work / f"shot-{i:03}.mp4"
            def render_shot(filters, destination):
                _ff(
                    "-ss",
                    f"{start / FPS:.6f}",
                    *_input(m.path),
                    "-map",
                    "0:V:0",
                    "-an",
                    "-sn",
                    "-map_metadata",
                    "-1",
                    "-vf",
                    filters,
                    "-frames:v",
                    str(frames),
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    *color.SDR_TAGS,
                    "-video_track_timescale",
                    "30000",
                    str(destination.resolve()),
                    cwd=work,
                )
            render_shot(vf, video)
            if auto_review and color_match:
                # Fit bars would bias encoded-vs-reference color comparisons.
                if framing == "fit" and abs(m.width/m.height - width/height) > .01:
                    shot_report[-1]["encoded_review"] = {
                        "status": "unmeasured", "reason": "Letterbox/pillarbox would bias color comparison",
                        "attempted": False, "accepted": False,
                    }
                else:
                    residual_lut = work / f"review-{i:03}.cube"
                    candidate = work / f"candidate-{i:03}.mp4"
                    def render_candidate(lut_path, dest):
                        second = f"format=gbrp,lut3d=file={lut_path.name}:interp=tetrahedral"
                        corrected_grade = color.pipeline(grade, second)
                        corrected = _video_filter(
                            m, width, height, frames, framing, corrected_grade, motion, crop,
                            retime=motion_fx.time_filter(timing_keys,FPS),
                        )
                        render_shot(corrected, dest)
                    safe_start = a + (beat.incoming.after if beat.incoming else 0)
                    safe_stop = b - (next_beat.incoming.before if next_beat and next_beat.incoming else 0)
                    stable = [j for j in range(safe_start, safe_stop) if j not in source_flashes]
                    result = review.review_shot(
                        pixels[stable], video, candidate, frames, residual_lut, render_candidate,
                        allow_revision=not full_trip and review_attempts < review.MAX_REVISIONS,
                    )
                    review_attempts += int(result["attempted"])
                    shot_report[-1]["encoded_review"] = result
                    candidate.unlink(missing_ok=True)
            chunks.append(f"file {video.name}\nduration {duration:.9f}\n")
            if soundtrack == "original" and any(s.audio for s in sources):
                wav = work / f"shot-{i:03}.wav"
                _shot_audio(m, start, frames, wav)
                audio_chunks.append(wav)
            ref_t += frames
        playlist = work / "shots.txt"
        playlist.write_text("".join(chunks), encoding="utf-8")
        args = [
            "-protocol_whitelist",
            "file",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(playlist),
        ]
        if windows or viewfinder or pulse_looks or editorial:
            # Normalize the edit list into an MP4 first. Decoding directly from
            # a concat demuxer can drop reordered frames at short GOP boundaries.
            plate = work / "assembled.mp4"
            _ff(
                *args,
                "-map",
                "0:v:0",
                "-map_metadata",
                "-1",
                "-c:v",
                "copy",
                "-t",
                f"{total / FPS:.6f}",
                str(plate),
            )
            if windows or pulse_looks:
                transitioned = work / "transitioned.mp4"
                style.render_transitions(
                    plate, transitioned, width, height, total, windows, pulses=pulse_looks
                )
                plate = transitioned
            args = (["-reinit_filter", "0"] if viewfinder or editorial else []) + _input(plate)
        audio_index = 1
        if viewfinder:
            overlay = work / "viewfinder.png"
            typeface = style.render_viewfinder(
                viewfinder, "" if editorial else (viewfinder_label if recording_overlay else viewfinder_label.upper()),
                width, height, overlay, font_path, recording=recording_overlay
            )
            args += ["-protocol_whitelist", "file", "-f", "image2", "-i", str(overlay)]
            audio_index = 2
        if editorial:
            from .personal_editorial import render_title
            title_overlay = work / "editorial.png"
            render_title(title_overlay, viewfinder_label, editorial_subtitle, width, height, font_path)
            args += ["-protocol_whitelist", "file", "-f", "image2", "-i", str(title_overlay)]
            audio_index += 1
        audio = work / "soundtrack.wav"
        if audio_chunks:
            with wave.open(str(audio), "wb") as out:
                out.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                for chunk in audio_chunks:
                    with wave.open(str(chunk), "rb") as shot:
                        out.writeframes(shot.readframes(shot.getnframes()))
            args += ["-i", str(audio)]
        elif soundtrack == "reference":
            args += _input(ref.path)
        if viewfinder or editorial:
            graph = "[0:v:0]settb=1/30000,setpts=N*1000[plate]"
            previous = "plate"
            if viewfinder:
                graph += ";[plate][1:v:0]overlay=format=yuv420:eof_action=repeat[hud]"
                previous = "hud"
            if editorial:
                index = 2 if viewfinder else 1
                # The opening title is timed independently from the persistent HUD.
                graph += f";[{previous}][{index}:v:0]overlay=format=yuv420:eof_action=repeat:enable='lt(t,3)'[styled]"
            else:
                graph += ";[hud]null[styled]"
            args += [
                "-filter_complex_threads",
                "2",
                "-filter_complex",
                graph,
                "-map",
                "[styled]",
                "-map_metadata",
                "-1",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-r",
                str(FPS),
                "-fps_mode",
                "cfr",
                "-video_track_timescale",
                "30000",
            ]
        else:
            args += ["-map", "0:v:0", "-map_metadata", "-1", "-c:v", "copy"]
        if audio_chunks or soundtrack == "reference":
            args += [
                "-map",
                f"{audio_index}:a:0",
                "-af",
                "apad",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        tmp_output = work / "result.mp4"
        # Overlay filter negotiation can leave stream color metadata unset.
        # Every branch feeds BT.709 pixels; mark the H.264 stream explicitly.
        _ff(
            *args,
            *color.SDR_TAGS,
            "-bsf:v",
            "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-t",
            f"{total / FPS:.6f}",
            "-movflags",
            "+faststart+write_colr",
            str(tmp_output),
            timeout=900 if full_trip else 180,
        )
        count = _frame_count(tmp_output)
        if count != total:
            raise EditError(
                f"Render timing check failed ({count if count is not None else 'unknown'} of {total} frames). "
                "No partial edit was saved."
            )
        if auto_review:
            # Measure the assembled MP4, not the requested edit list. A visual
            # detector cannot confirm every cut between similarly composed shots.
            encoded = _probe(tmp_output)
            if (encoded.width, encoded.height) != (width, height):
                raise EditError("Render shape check failed.")
            ignored = [(a, b) for a, b, _ in windows]
            ignored.extend((f-3, f+4) for f in pulse_looks)
            hard_boundaries = [event.frame for event in events if event.kind == "hard_cut"]
            try:
                evidence = review.cadence_evidence(
                    hard_boundaries, _detect_cuts(tmp_output, sensitivity), total, ignored
                )
            except EditError:
                evidence = {"status": "unmeasured", "reason": "Scene-change detector unavailable"}
            results = [shot["encoded_review"] for shot in shot_report if "encoded_review" in shot]
            measured = [item for item in results if item.get("selected_distance") is not None]
            final_review = {
                "status": "measured", "verified_frames": count,
                "verified_shape": [encoded.width, encoded.height],
                "shot_color_samples_measured": len(measured),
                "corrections_attempted": review_attempts,
                "corrections_accepted": sum(item["accepted"] for item in results),
                "revision_budget": review.MAX_REVISIONS,
                "cadence_evidence": evidence,
                "limitations": [
                    "Color checks use pre-transition encoded shots; final overlays and transition pixels may differ.",
                    "Temporal validation samples are not an independent aesthetic or generalization test.",
                    "Exact font, transition, cinematic composition and subjective likeness are not certified.",
                ],
            }
        tmp_output.chmod(0o600)
        # Atomic publication that cannot overwrite a file created during the render.
        try:
            output.hardlink_to(tmp_output)
        except FileExistsError as exc:
            raise EditError(
                "The output already exists. Choose a new filename."
            ) from exc
    typography_match = None
    if typeface:
        typography_match = (
            "supplied font" if font_path else
            "visual approximation" if typography_reference else
            "default recording font"
        )
    title = viewfinder_label if recording_overlay else viewfinder_label.upper()
    used_references = [analysis.beats[j].reference for j in style_indices]
    return {
        "report_schema": "reference-cut/report-1",
        "fps": FPS,
        "duration": total / FPS,
        "duration_mode": duration_mode,
        "reference_duration": reference_total / FPS,
        "reference_cuts": sum(analysis.reference_cuts),
        "reference_count": len(refs),
        "references": [
            {
                "number": i + 1,
                "duration": round(media.duration, 3),
                "detected_cuts": analysis.reference_cuts[i],
                "analyzed_active_picture": analysis.active_areas[i] is not None,
                "used_shots": used_references.count(i),
            }
            for i, media in enumerate(refs)
        ],
        "width": width,
        "height": height,
        "frame_shape": frame_shape,
        "cuts": len(lengths) - 1,
        "shot_seconds": [round(n / FPS, 3) for n in lengths],
        "footage_used": len({src for src, _ in assignments}),
        "footage_batch": batch_report,
        "source_coverage": ({
            "status": "complete", "ordering": trip_order,
            "usable_sources": len(sources), "uploaded": len(footage),
            "skipped": skipped_sources,
            "excerpts": [dict(row, chapter=chapter)
                         for row, chapter in zip(coverage, trip_chapters)],
            "limitations": "Capture-time gaps group chapters; semantic scene understanding is not verified.",
        } if full_trip else None),
        "style": {
            "shots": shot_report,
            "encoded_review": final_review,
            "planning": planning,
            "direction": {"changed_from_cadence_plan": direction_changes},
            "cadence": {
                "reference_shots": len(analysis.beats),
                "reference_flash_pulses": len(source_flashes),
                "rendered_flash_pulses": len(pulse_looks),
                "rendered_transitions": len(windows),
            },
            "flash_times": [round(frame / FPS, 3) for frame in sorted(pulse_looks)],
            "editorial_title": {
                "rendered": editorial,
                "headline": viewfinder_label if editorial else None,
                "subtitle": editorial_subtitle if editorial else None,
                "duration": min(3.0, total / FPS) if editorial else 0.0,
                "font_match": "user-selected preset, not inferred from reference"
                if editorial else None,
            },
            "viewfinder": {
                "rendered": viewfinder is not None,
                "label": (title or None) if viewfinder and not editorial else None,
                "recording_marks": recording_overlay and viewfinder is not None,
                "typography_reference": typography_reference,
                "font": typeface,
                "font_match": typography_match,
                "silhouette_score": round(viewfinder.face_score, 3) if viewfinder and viewfinder.face and not font_path else None,
                "status": (
                    "Recording overlay applied"
                    if viewfinder and recording_overlay
                    else "Rebuilt paired viewfinder labels"
                    if viewfinder
                    else (
                        "No supported viewfinder layout was detected"
                        if design_match
                        else "Disabled"
                    )
                ),
            },
            "transitions": [
                {
                    "time": round(event.frame / FPS, 3),
                    "type": event.kind,
                    "rendered": (
                        "approximated"
                        if any(t is event for _, _, t in windows)
                        else (
                            "cut"
                            if event.kind == "hard_cut"
                            else "unclassified: cut fallback"
                        )
                    ),
                    "span_sec": next(
                        (round((b - a) / FPS, 3) for a, b, t in windows if t is event),
                        0,
                    ),
                    "direction": event.direction or None,
                    "renderer": "hyperframes_sdf_iris" if event.kind == "radial_iris"
                    and any(t is event for _, _, t in windows) else None,
                    "moving_inputs": event.kind in {"cross_zoom", "whip_blur", "dissolve", "directional_wipe", "radial_iris"}
                    and any(t is event for _, _, t in windows),
                }
                for event in events
            ],
            "color_pipeline": {
                "hdr_inputs_converted": color.normalized_inputs(),
                "camera_lut": ({
                    "size": lut_size, "footage_inputs": len(sources),
                    "input_matrix": camera_lut_matrix, "input_range": camera_lut_range,
                    "output": "Rec.709 SDR", "reference_unchanged": True,
                } if lut_size else None),
            },
            "audio_rhythm": audio_rhythm,
            "not_reconstructed": [
                "Original filter or LUT presets",
                "Exact retiming or speed ramps",
                "Speech captions, logos and other custom graphics",
                "Dialogue understanding or transcription; local AI sees still frames only",
                "Reference music and sound effects unless reference soundtrack is selected",
                "Baked-in captions, graphics and cuts in your source clips are not removed",
                "Transitions without a confident supported visual cue",
            ],
        },
    }
