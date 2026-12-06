"""Local, deterministic reference matching using FFmpeg. No cloud calls."""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

FPS = 30
MAX_REFERENCE_SEC = 180
MAX_SOURCE_SEC = 1800
MAX_CLIPS = 24
MAX_SHOTS = 220
MIN_SHOT_FRAMES = 7  # avoid single-frame detection noise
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


def _run(tool: str, *args: str, timeout: int = 180) -> str:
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


def _ff(*args: str) -> str:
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
        return Media(
            path,
            duration,
            width,
            height,
            any(s["codec_type"] == "audio" for s in streams),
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


def _detect_cuts(path: Path, sensitivity: float) -> list[float]:
    # Use only real video, normalized timestamps and fixed-size frames for analysis.
    output = _ff(
        *_input(path),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-vf",
        f"scale=192:-2,setpts=PTS-STARTPTS,select='gt(scene,{sensitivity:.3f})',metadata=print:file=-",
        "-f",
        "null",
        "-",
    )
    return [float(t) for t in re.findall(r"pts_time:([-+\deE.]+)", output)]


def _tone(
    path: Path, start: float = 0, duration: float = 12
) -> tuple[float, float] | None:
    data = _ff(
        "-ss",
        f"{start:.6f}",
        *_input(path),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-t",
        f"{duration:.6f}",
        "-vf",
        "scale=64:64,format=yuv420p,fps=4:start_time=0:round=up,signalstats,metadata=print:file=-",
        "-f",
        "null",
        "-",
    )
    luma, saturation = (
        [float(v) for v in re.findall(rf"lavfi\.signalstats\.{k}=([\d.]+)", data)]
        for k in ("YAVG", "SATAVG")
    )
    if not luma or not saturation:
        return None
    return statistics.median(luma), statistics.median(saturation)


def _allocate(lengths: list[int], capacities: list[int]) -> list[tuple[int, int]]:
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
                    choices, key=lambda i: (i in neighbors, clips_used[i], left[i], i)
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
    reference_tone: tuple[float, float] | None,
    source_tone: tuple[float, float] | None,
    punch_in: bool = False,
) -> str:
    if framing == "fit":
        framing_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )
    else:
        framing_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:"
            f"force_divisible_by=2,crop={width}:{height}"
        )
    filters = [
        f"scale={max(2, (media.width // 2) * 2)}:{max(2, (media.height // 2) * 2)}",
        "setsar=1",
        framing_filter,
        f"fps={FPS}:start_time=0:round=near",
    ]
    if punch_in:
        filters.extend(
            ["scale=ceil(iw*1.08/2)*2:ceil(ih*1.08/2)*2", f"crop={width}:{height}"]
        )
    if reference_tone and source_tone:
        bright = min(
            0.08, max(-0.08, (reference_tone[0] - source_tone[0]) / 255 * 0.55)
        )
        sat = min(1.3, max(0.7, 1 + (reference_tone[1] - source_tone[1]) / 128))
        filters.append(f"eq=brightness={bright:.4f}:saturation={sat:.4f}")
    filters.extend(
        [
            "tpad=stop_mode=clone:stop_duration=0.25",
            f"trim=end_frame={frames}",
            "setpts=PTS-STARTPTS",
            "format=yuv420p",
        ]
    )
    return ",".join(filters)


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


def create_edit(
    reference: Path,
    footage: list[Path],
    output: Path,
    *,
    soundtrack: str = "original",
    sensitivity: float = 0.30,
    framing: str = "fill",
    color_match: bool = True,
) -> dict:
    """Render the selected reference's cuts using only the supplied original video."""
    if not 1 <= len(footage) <= MAX_CLIPS:
        raise EditError(f"Choose 1 to {MAX_CLIPS} footage clips.")
    if soundtrack not in {"original", "silent", "reference"}:
        raise EditError("Choose original, silent, or reference audio.")
    if framing not in {"fill", "fit"} or not 0.12 <= sensitivity <= 0.65:
        raise EditError("Invalid framing or cut sensitivity.")
    if output.suffix.lower() != ".mp4":
        raise EditError("The output filename must end in .mp4.")
    if output.resolve() in {p.resolve() for p in [reference, *footage]}:
        raise EditError("The output cannot overwrite an input video.")
    if output.exists():
        raise EditError("The output already exists. Choose a new filename.")
    ref = _probe(reference)
    if ref.duration > MAX_REFERENCE_SEC:
        raise EditError("Trim the reference to 3 minutes or less.")
    if soundtrack == "reference" and not ref.audio:
        raise EditError(
            "This reference has no soundtrack. Choose original audio or mute."
        )
    sources = [_probe(path) for path in footage]
    lengths = _reference_shots(ref.duration, _detect_cuts(ref.path, sensitivity))
    assignments = _allocate(
        lengths, [math.floor(m.duration * FPS + 1e-6) for m in sources]
    )
    width, height = _dimensions(ref)
    total = sum(lengths)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".render-", dir=output.parent) as tmp:
        work = Path(tmp)
        chunks: list[str] = []
        audio_chunks: list[Path] = []
        ref_t = 0
        previous_punch = False
        for i, ((source, start), frames) in enumerate(zip(assignments, lengths)):
            m = sources[source]
            duration = frames / FPS
            ref_tone = _tone(ref.path, ref_t / FPS, duration) if color_match else None
            src_tone = _tone(m.path, start / FPS, duration) if ref_tone else None
            contiguous = (
                i > 0
                and assignments[i - 1][0] == source
                and start - assignments[i - 1][1] - lengths[i - 1] < 5
            )
            punch_in = contiguous and framing == "fill" and not previous_punch
            previous_punch = punch_in
            vf = _video_filter(
                m, width, height, frames, framing, ref_tone, src_tone, punch_in
            )
            video = work / f"shot-{i:03}.mp4"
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
                vf,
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
                "-video_track_timescale",
                "30000",
                str(video),
            )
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
        args += ["-map", "0:v:0", "-map_metadata", "-1", "-c:v", "copy"]
        if audio_chunks or soundtrack == "reference":
            args += ["-map", "1:a:0", "-af", "apad", "-c:a", "aac", "-b:a", "192k"]
        tmp_output = work / "result.mp4"
        _ff(
            *args,
            "-t",
            f"{total / FPS:.6f}",
            "-movflags",
            "+faststart",
            str(tmp_output),
        )
        tmp_output.chmod(0o600)
        # Atomic publication that cannot overwrite a file created during the render.
        try:
            output.hardlink_to(tmp_output)
        except FileExistsError as exc:
            raise EditError(
                "The output already exists. Choose a new filename."
            ) from exc
    return {
        "duration": total / FPS,
        "width": width,
        "height": height,
        "cuts": len(lengths) - 1,
        "shot_seconds": [round(n / FPS, 3) for n in lengths],
        "footage_used": len({src for src, _ in assignments}),
    }
