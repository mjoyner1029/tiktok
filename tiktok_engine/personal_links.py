"""Public TikTok video links for the local editor. No cookies or accounts."""

import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from .personal_edit import MAX_REFERENCE_SEC, EditError

_SHORT = re.compile(r"/(?:t/)?[A-Za-z0-9_]{4,32}/?")
_VIDEO = re.compile(r"/@[A-Za-z0-9._-]{1,64}/video/[0-9]{10,24}/?")


def tiktok_video_url(value: str) -> str:
    try:
        url = urlsplit(value.strip())
    except ValueError as exc:
        raise EditError("Paste a public TikTok video or share link.") from exc
    host = url.netloc.lower()
    canonical = host in {"www.tiktok.com", "tiktok.com"} and _VIDEO.fullmatch(url.path)
    short = (
        (host in {"www.tiktok.com", "tiktok.com"} and url.path.startswith("/t/"))
        or host in {"vm.tiktok.com", "vt.tiktok.com"}
    ) and _SHORT.fullmatch(url.path)
    if url.scheme != "https" or not (canonical or short):
        raise EditError(
            "Paste a public TikTok video or share link, not a profile or playlist."
        )
    # Discard tracking parameters. Normalize www share links for TikTokVM.
    if host == "tiktok.com":
        host = "www.tiktok.com"
    return f"https://{host}{url.path}"


def download_reference(value: str, folder: Path) -> Path:
    url = tiktok_video_url(value)
    executable = shutil.which("yt-dlp")
    if not executable:
        raise EditError(
            "Install yt-dlp to use TikTok links, or drop in a reference video file."
        )
    dest = folder / "tiktok-reference.mp4"
    if dest.exists():
        raise EditError("The temporary TikTok reference path is already in use.")
    try:
        result = subprocess.run(
            [
                executable,
                "--ignore-config",
                "--no-plugin-dirs",
                "--no-playlist",
                "--no-warnings",
                "--no-progress",
                "--no-cache-dir",
                "--use-extractors",
                "TikTok,vm[.]tiktok",
                "--socket-timeout",
                "12",
                "--retries",
                "1",
                "--match-filters",
                f"duration <=? {MAX_REFERENCE_SEC}",
                "--max-filesize",
                "200M",
                "--format",
                "bestvideo[ext=mp4][protocol=https][acodec=none]",
                "--output",
                str(dest.resolve()),
                "--",
                url,
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=110,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EditError(
            "TikTok did not deliver the reference. Try uploading the video file."
        ) from exc
    if (
        result.returncode
        or not dest.is_file()
        or not 0 < dest.stat().st_size <= 200 * 1024**2
    ):
        raise EditError(
            "Could not retrieve video-only TikTok footage. This link may lack a separate silent video stream, be restricted, or exceed 3 minutes. "
            "If you have a copy you can use, upload the video file instead."
        )
    return dest
