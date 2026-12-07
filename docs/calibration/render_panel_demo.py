"""Silent, opt-in moving-panel demo using four ranges of a local Archive.13 video."""

from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np

from tiktok_engine.personal_panels import right_panels


def demo(source: Path, output: Path) -> None:
    if not source.is_file() or output.exists() or output.suffix.lower() != ".mp4":
        raise ValueError("Use an existing local input and a new .mp4 output.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required.")
    common=[ffmpeg,"-v","error","-nostdin"]
    frames,height,width=30,800,450
    # Main showroom shot plus three independent angles: sneaker, staircase,
    # and exterior crowd. These timestamps apply only to the calibration input.
    starts=[16.60,3.36,10.47,1.00]
    samples=[]
    for start in starts:
        raw=subprocess.check_output([
            *common,"-filter_threads","2","-ss",str(start),"-i",str(source),
            "-an","-vf",f"fps=30,scale={width}:{height},setsar=1",
            "-t","1","-frames:v",str(frames),"-pix_fmt","rgb24",
            "-f","rawvideo","-",
        ])
        data=np.frombuffer(raw,np.uint8)
        if len(data)!=frames*height*width*3:
            raise ValueError(f"The demo source is missing footage at {start}s.")
        samples.append(data.reshape(frames,height,width,3))
    result=np.stack([
        right_panels(samples[0][i],[clip[i] for clip in samples[1:]],i/(frames-1))
        for i in range(frames)
    ])
    subprocess.run([
        *common,"-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}",
        "-r","30","-i","-","-an","-c:v","libx264","-threads","2","-preset","fast",
        "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(output),
    ],check=True,input=result.tobytes())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    demo(args.source,args.output)
