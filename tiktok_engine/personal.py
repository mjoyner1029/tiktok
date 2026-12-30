"""Run a single-user reference editor on the loopback interface."""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import re
import secrets
import shutil
import struct
import tempfile
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .personal_edit import (
    DEFAULT_VISION_MODEL,
    FRAME_SHAPES,
    MAX_CLIPS,
    MAX_REFERENCES,
    VISION_MODELS,
    EditError,
    _validate_duration,
    create_edit,
    valid_overlay_text,
)
from .personal_links import download_reference, tiktok_video_url

HOST = "127.0.0.1"
MAX_UPLOAD = 4 * 1024**3
MAX_MANIFEST = 8192
BUFFER = 1024**2
ASSETS = Path(__file__).with_name("personal_ui")
VIDEO_ROUTE = re.compile(r"/video/([0-9a-f]{32})\.mp4")
RANGE = re.compile(r"bytes=([0-9]{0,18})-([0-9]{0,18})")
LOG = logging.getLogger(__name__)


def read_job(stream, body_size: int, directory: Path) -> tuple[dict, list[Path]]:
    """Read a bounded JSON manifest followed by fixed-length file byte streams."""
    if not 4 <= body_size <= MAX_UPLOAD + MAX_MANIFEST + 4:
        raise EditError("The combined upload must be no larger than 4 GB.")
    header = stream.read(4)
    if len(header) != 4:
        raise EditError("The upload was interrupted.")
    (size,) = struct.unpack("!I", header)
    if not 1 <= size <= min(MAX_MANIFEST, body_size - 4):
        raise EditError("Invalid upload header.")
    try:
        options = json.loads(stream.read(size))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise EditError("Invalid upload metadata.") from exc
    required = {
        "lengths",
        "soundtrack",
        "sensitivity",
        "framing",
        "color_match",
    }
    allowed = required | {
        "reference_url",
        "reference_urls",
        "reference_file_count",
        "recording_overlay",
        "design_match",
        "auto_review",
        "viewfinder_label",
        "overlay_mode",
        "editorial_subtitle",
        "ai_planning",
        "story_note",
        "duration_mode",
        "duration_seconds",
        "frame_shape",
        "has_overlay_font",
        "has_camera_lut",
        "camera_lut_matrix",
        "camera_lut_range",
    }
    if not isinstance(options, dict) or not required <= options.keys() <= allowed:
        raise EditError("Invalid editor options.")
    _validate_duration(
        options.get("duration_mode", "match"), options.get("duration_seconds")
    )
    modern = "reference_urls" in options or "reference_file_count" in options
    font = options.get("has_overlay_font", False)
    lut = options.get("has_camera_lut", False)
    if (type(lut) is not bool or options.get("camera_lut_matrix", "bt2020") not in ("bt709", "bt2020")
            or options.get("camera_lut_range", "tv") not in ("tv", "pc")):
        raise EditError("Invalid camera LUT settings.")
    options.setdefault("frame_shape", "footage" if modern else "reference")
    options.setdefault("recording_overlay", modern)
    options.setdefault("viewfinder_label", "" if modern else "CLIP")
    if type(font) is not bool or options["frame_shape"] not in FRAME_SHAPES:
        raise EditError("Invalid overlay font or frame shape setting.")
    if (
        type(options.get("design_match", True)) is not bool
        or type(options.get("auto_review", False)) is not bool
        or type(options["recording_overlay"]) is not bool
        or not valid_overlay_text(options["viewfinder_label"])
    ):
        raise EditError("Use a single overlay text line of up to 48 characters.")
    if (
        options.get("overlay_mode", "recording") not in ("recording", "editorial")
        or not valid_overlay_text(options.get("editorial_subtitle", ""))
    ):
        raise EditError("Choose a valid title mode and a subtitle up to 48 characters.")
    note = options.get("story_note", "")
    if (
        type(options.get("ai_planning", False)) is not bool
        or not isinstance(note, str)
        or len(note) > 480
    ):
        raise EditError("Invalid local AI planning settings.")
    if modern:
        urls = options.get("reference_urls", [])
        file_count = options.get("reference_file_count", 0)
        if options.pop("reference_url", None) is not None:
            raise EditError("Supply references in one upload format.")
        if (
            not isinstance(urls, list) or type(file_count) is not int
            or not 0 <= file_count <= MAX_REFERENCES
            or len(urls) + file_count > MAX_REFERENCES
            or not all(isinstance(url, str) and 0 < len(url) <= 2048 for url in urls)
        ):
            raise EditError(f"Use at most {MAX_REFERENCES} TikTok links or video files total.")
    else:
        url = options.pop("reference_url", None)
        if url is not None and not isinstance(url, str):
            raise EditError("Invalid reference link.")
        urls = [url] if url else []
        file_count = int(not urls)
    normalized = []
    for i, url in enumerate(urls):
        try:
            link = tiktok_video_url(url)
        except EditError as exc:
            raise EditError(f"Reference link {i + 1}: {exc}") from exc
        if link.rstrip("/") not in {u.rstrip("/") for u in normalized}:
            normalized.append(link)
    if not normalized and not file_count:
        raise EditError("Add at least one TikTok link or reference video file.")
    if normalized and options["soundtrack"] == "reference":
        raise EditError("Reference audio is available only from a file you supply, not a URL.")
    options["reference_urls"] = normalized
    options["reference_file_count"] = file_count
    lengths = options.pop("lengths")
    offset = file_count + int(font) + int(lut)
    if (
        not isinstance(lengths, list)
        or not 1 + offset <= len(lengths) <= MAX_CLIPS + offset
    ):
        raise EditError(f"Choose a reference and 1 to {MAX_CLIPS} footage clips.")
    if any(type(n) is not int or n < 1 for n in lengths):
        raise EditError("An uploaded file is empty or invalid.")
    if lut and lengths[-1] > 16 * 1024**2:
        raise EditError("Use a .cube LUT under 16 MiB.")
    if font and lengths[-1-int(lut)] > 8 * 1024**2:
        raise EditError("Use a TTF or OTF font under 8 MiB.")
    if sum(lengths) != body_size - size - 4 or sum(lengths) > MAX_UPLOAD:
        raise EditError("The upload size does not match its files.")
    sensitivity = options["sensitivity"]
    if (
        options["soundtrack"] not in ("original", "silent", "reference")
        or options["framing"] not in ("fill", "fit")
        or type(options["color_match"]) is not bool
        or type(sensitivity) not in (float, int)
        or not 0.12 <= sensitivity <= 0.65
    ):
        raise EditError("Invalid editing settings.")
    files = []
    for i, n in enumerate(lengths):
        path = directory / f"input-{i:02d}.media"
        with path.open("xb") as dest:
            while n:
                data = stream.read(min(n, BUFFER))
                if not data:
                    raise EditError("The upload was interrupted.")
                dest.write(data)
                n -= len(data)
        files.append(path)
    return options, files


class EditorServer(ThreadingHTTPServer):
    def __init__(
        self, port: int, output: Path, vision_model: str = DEFAULT_VISION_MODEL
    ):
        super().__init__((HOST, port), EditorHandler)
        self.origin = f"http://{HOST}:{self.server_port}"
        self.token = secrets.token_hex(32)
        self.output = output.resolve()
        self.vision_model = vision_model
        self.jobs = threading.Lock()


class EditorHandler(BaseHTTPRequestHandler):
    server: EditorServer

    def setup(self):
        self.request.settimeout(60)
        super().setup()

    def log_message(self, format, *args):
        pass  # Don't log local file IDs, headers, or reference links.

    def _headers(self, status: int, mime: str, size: int, **extra: str):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; media-src 'self'; base-uri 'none'; frame-ancestors 'none'; "
            "form-action 'none'",
        )
        for key, value in extra.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()

    def _send(self, data: bytes, mime: str, status: int = 200, **extra: str):
        self._headers(status, mime, len(data), **extra)
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, status: int, **data):
        self._send(json.dumps(data).encode(), "application/json; charset=utf-8", status)

    def _local(self) -> bool:
        origin = self.headers.get("Origin")
        fetch_site = self.headers.get("Sec-Fetch-Site")
        return (
            self.headers.get("Host") == self.server.origin.removeprefix("http://")
            and origin in (None, self.server.origin)
            and fetch_site in (None, "none", "same-origin")
        )

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._local():
            self._json(403, error="Open the editor using its local address.")
            return
        if self.path == "/":
            data = (
                (ASSETS / "index.html")
                .read_text()
                .replace("__EDITOR_TOKEN__", self.server.token)
            )
            self._send(data.encode(), "text/html; charset=utf-8")
        elif self.path == "/editor.js":
            self._send(
                (ASSETS / "editor.js").read_bytes(), "text/javascript; charset=utf-8"
            )
        elif self.path == "/editor.css":
            self._send((ASSETS / "editor.css").read_bytes(), "text/css; charset=utf-8")
        elif match := VIDEO_ROUTE.fullmatch(self.path):
            self._serve_video(match[1])
        else:
            self._json(404, error="Not found.")

    def _serve_video(self, code: str):
        path = self.server.output / f"{code}.mp4"
        if path.is_symlink() or not path.is_file():
            self._json(404, error="Video not found.")
            return
        with path.open("rb") as infile:
            size = path.stat().st_size
            start, end = 0, size - 1
            headers = {"Accept_Ranges": "bytes"}
            status = HTTPStatus.OK
            if (requested := self.headers.get("Range")) is not None:
                match = RANGE.fullmatch(requested)
                if match and (match[1] or match[2]):
                    if match[1]:
                        start, end = int(match[1]), (
                            min(end, int(match[2])) if match[2] else end
                        )
                    else:
                        start = max(0, size - int(match[2]))
                if (
                    not match
                    or not (match[1] or match[2])
                    or not 0 <= start <= end < size
                ):
                    self._send(b"", "video/mp4", 416, Content_Range=f"bytes */{size}")
                    return
                status = HTTPStatus.PARTIAL_CONTENT
                headers["Content_Range"] = f"bytes {start}-{end}/{size}"
            remaining = end - start + 1
            self._headers(status, "video/mp4", remaining, **headers)
            if self.command == "HEAD":
                return
            infile.seek(start)
            try:
                while remaining:
                    data = infile.read(min(BUFFER, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A browser seek may cancel the previous video request.

    def do_POST(self):
        if not self._local() or not hmac.compare_digest(
            self.headers.get("X-Editor-Token", "").encode(), self.server.token.encode()
        ):
            self._json(403, error="Reload the local editor before starting a job.")
            return
        if self.path != "/edit":
            self._json(404, error="Not found.")
            return
        raw_length = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not re.fullmatch(
            "[0-9]{1,24}", raw_length
        ):
            self._json(411, error="A file upload with a known size is required.")
            return
        if self.headers.get("Content-Type") != "application/octet-stream":
            self._json(415, error="Unsupported upload type.")
            return
        if not self.server.jobs.acquire(blocking=False):
            self._json(
                409, error="One edit is already processing. Wait for it to finish."
            )
            return
        try:
            with tempfile.TemporaryDirectory(prefix="personal-edit-") as tmp:
                directory = Path(tmp)
                options, files = read_job(self.rfile, int(raw_length), directory)
                lut = files.pop() if options.pop("has_camera_lut", False) else None
                font = files.pop() if options.pop("has_overlay_font", False) else None
                if font:
                    with font.open("rb") as infile:
                        if infile.read(4) not in (
                            b"\x00\x01\x00\x00",
                            b"OTTO",
                            b"true",
                        ):
                            raise EditError("Choose a valid TTF or OTF overlay font.")
                urls = options.pop("reference_urls")
                file_count = options.pop("reference_file_count")
                references = []
                for i, url in enumerate(urls):
                    try:
                        folder = directory
                        if len(urls) > 1:
                            folder = directory / f"reference-link-{i + 1}"
                            folder.mkdir()
                        references.append(download_reference(url, folder))
                    except EditError as exc:
                        raise EditError(f"Reference link {i + 1}: {exc}") from exc
                references.extend(files[:file_count])
                code = secrets.token_hex(16)
                profile = create_edit(
                    references,
                    files[file_count:],
                    self.server.output / f"{code}.mp4",
                    vision_model=self.server.vision_model,
                    font_path=font,
                    camera_lut_path=lut,
                    **options,
                )
        except EditError as exc:
            status, response = 422, {"error": str(exc)}
        except (OSError, ValueError):
            LOG.exception("Local editor job failed")
            status, response = 500, {
                "error": "Could not finish the local edit. Check the terminal and disk space."
            }
        else:
            status, response = 200, {"profile": profile, "video": f"/video/{code}.mp4"}
        finally:
            self.server.jobs.release()
        try:
            self._json(status, **response)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--output-dir", type=Path, default=Path.home() / "Personal Video Edits"
    )
    parser.add_argument(
        "--vision-model",
        choices=VISION_MODELS,
        default=DEFAULT_VISION_MODEL,
        help="Installed local Ollama model used only when AI planning is enabled",
    )
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Choose a valid local port.")
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        parser.error("Install FFmpeg (including ffprobe) before starting the editor.")
    try:
        from PIL import ImageFont  # noqa: F401

        from . import personal_style  # noqa: F401
    except ImportError:
        parser.error(
            "Install local style analysis: python3 -m pip install -r requirements-personal.txt"
        )
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        server = EditorServer(args.port, args.output_dir, args.vision_model)
    except OSError as exc:
        parser.exit(1, f"Could not start the local editor: {exc}\n")
    with server:
        print(
            f"Open {server.origin} in your browser. Press Ctrl+C to stop.\n"
            f"Finished MP4s: {server.output}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
