"""Render the human test sequence from a local copy of the public Archive.13 input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess


def render(source: Path, output: Path) -> None:
    spec = json.loads(Path(__file__).with_name("archive13-story-benchmark.json").read_text())
    if output.exists() or output.resolve() == source.resolve():
        raise ValueError("Choose a new MP4 path that is not the source.")
    if output.suffix.lower() != ".mp4" or not source.is_file():
        raise ValueError("Supply an existing local input video and an MP4 output name.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is required.")
    cuts, count = spec["shots"], spec["frames"]
    spans = sorted((item["start"], item["start"] + item["frames"]) for item in cuts)
    if sum(s["frames"] for s in cuts) != count or any(
        a[1] > b[0] for a, b in zip(spans, spans[1:])
    ):
        raise ValueError("Benchmark plan has inconsistent frame counts or reused frames.")
    graph = ["[0:v]fps=30,scale=450:800,setsar=1,split="
             + str(len(cuts)) + "".join(f"[s{i}]" for i in range(len(cuts)))]
    for i, item in enumerate(cuts):
        a, n = item["start"], item["frames"]
        graph.append(f"[s{i}]trim=start_frame={a}:end_frame={a+n},setpts=PTS-STARTPTS[v{i}]")
    graph.append(
        "".join(f"[v{i}]" for i in range(len(cuts)))
        + f"concat=n={len(cuts)}:v=1:a=0,settb=expr=1/30000,setpts=N*1000[out]"
    )
    subprocess.run(
        [ffmpeg, "-v", "error", "-nostdin", "-n", "-i", str(source),
         "-filter_complex_threads", "2", "-filter_complex", ";".join(graph),
         "-map", "[out]", "-an", "-r", "30", "-fps_mode", "cfr",
         "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-video_track_timescale", "30000",
         "-movflags", "+faststart", str(output)],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.source, args.output)
