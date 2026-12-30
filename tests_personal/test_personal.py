import io
import json
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

from tiktok_engine.personal import EditorServer, read_job
from tiktok_engine.personal_edit import (
    EditError,
    _allocate,
    _reference_shots,
    create_edit,
)
from tiktok_engine.personal_links import download_reference, tiktok_video_url


def upload_body(media: list[bytes], **options) -> bytes:
    manifest = json.dumps(
        {
            "lengths": [len(data) for data in media],
            "reference_url": None,
            "framing": "fill",
            "soundtrack": "original",
            "sensitivity": 0.30,
            "color_match": True,
            **options,
        }
    ).encode()
    return struct.pack("!I", len(manifest)) + manifest + b"".join(media)


class PlanningTests(unittest.TestCase):
    def test_boundary_noise_does_not_move_duration(self):
        self.assertEqual(_reference_shots(3, [0.1, 0.8, 0.82, 2.1, 2.96]), [24, 39, 27])

    def test_allocate_shots_fit_without_reusing_frames(self):
        lengths, capacities = [21, 34, 13, 18, 10], [66, 60]
        allocated = _allocate(lengths, capacities)
        for source, capacity in enumerate(capacities):
            intervals = [
                (start, start + n)
                for (src, start), n in zip(allocated, lengths)
                if src == source
            ]
            prior = 0
            for start, end in intervals:
                self.assertGreaterEqual(start, prior)
                self.assertLessEqual(end, capacity)
                prior = end

    def test_allocate_rejects_short_footage(self):
        with self.assertRaises(EditError):
            _allocate([31], [15, 17])
        with self.assertRaises(EditError):
            _allocate([25, 15], [30, 9])

    def test_upload_rejects_metadata_mismatch(self):
        data = upload_body([b"a", b"b"], lengths=[1, 2])
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(EditError):
            read_job(io.BytesIO(data), len(data), Path(directory))

    def test_direct_and_short_links(self):
        short = "https://www.tiktok.com/t/Za1b2C3/"
        self.assertEqual(tiktok_video_url(short + "?tracking=1"), short)
        self.assertEqual(
            tiktok_video_url(
                "https://tiktok.com/@creator/video/1234567891234567890?tracking=1"
            ),
            "https://www.tiktok.com/@creator/video/1234567891234567890",
        )
        for value in (
            "https://www.example.org/t/Za1b2C3/",
            "https://www.tiktok.com/@creator",
            "http://www.tiktok.com/t/Za1b2C3/",
            "https://www.tiktok.com:9999/t/Za1b2C3/",
        ):
            with self.assertRaises(EditError):
                tiktok_video_url(value)

    def test_downloader_uses_only_explicit_reference_and_reports_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            url = "https://www.tiktok.com/t/Za1b2C3/"
            with patch(
                "tiktok_engine.personal_links.shutil.which", return_value="yt-dlp"
            ), patch(
                "tiktok_engine.personal_links.subprocess.run",
                return_value=subprocess.CompletedProcess([], 1),
            ) as call, self.assertRaisesRegex(
                EditError, "upload the video"
            ):
                download_reference(url, target)
            command = call.call_args.args[0]
            self.assertEqual(command[-2:], ["--", url])
            self.assertIn("--ignore-config", command)
            self.assertEqual(command[command.index("--format")+1], "bestvideo[ext=mp4][protocol=https][acodec=none]")


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg not installed"
)
class PersonalRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.reference = cls.root / "reference.mp4"
        cls.a, cls.b = cls.root / "footage-a.mp4", cls.root / "footage-b.webm"
        cls.ff(
            "-f",
            "lavfi",
            "-i",
            "color=black:s=90x160:r=30:d=0.8",
            "-f",
            "lavfi",
            "-i",
            "color=white:s=90x160:r=30:d=1.3",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=90x160:r=30:d=0.9",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=48000:duration=3",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "3:a:0",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(cls.reference),
        )
        cls.ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x90:r=30:d=2.8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2.8",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(cls.a),
        )
        cls.ff(
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=90x160:r=30:d=2.8",
            "-c:v",
            "libvpx-vp9",
            str(cls.b),
        )

    @staticmethod
    def ff(*args):
        return subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", *args],
            check=True,
            capture_output=True,
        ).stdout

    def assert_timeline(self, result):
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time:stream=width,height,nb_frames",
                "-of",
                "json",
                str(result),
            ]
        )
        data = json.loads(probe)
        self.assertEqual(
            data["streams"][0], {"width": 90, "height": 160, "nb_frames": "90"}
        )
        timestamps = [float(f["best_effort_timestamp_time"]) for f in data["frames"]]
        self.assertEqual(len(timestamps), 90)
        for i, stamp in enumerate(timestamps):
            self.assertAlmostEqual(stamp, i / 30, places=5)

    def test_reference_audio_only_when_requested(self):
        output = self.root / "reference-audio.mp4"
        profile = create_edit(
            self.reference, [self.a, self.b], output, soundtrack="reference"
        )
        self.assertEqual(profile["shot_seconds"], [0.8, 1.3, 0.9])
        self.assert_timeline(output)
        # The opening audio is from the 660 Hz reference, not the 440 Hz footage.
        audio = self.ff(
            "-i",
            str(output),
            "-t",
            "0.2",
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-",
        )
        samples = struct.unpack(f"<{len(audio) // 2}h", audio)
        crossings = sum(a < 0 <= b for a, b in pairwise(samples))
        self.assertTrue(125 <= crossings <= 137, crossings)

    def test_real_http_editor_upload_and_seek(self):
        out = self.root / "exports"
        server = EditorServer(0, out)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
            self.addCleanup(conn.close)
            conn.request("GET", "/")
            html = conn.getresponse().read().decode()
            token = re.search(r'name="editor-token" content="([a-f0-9]+)"', html)[1]
            conn.request(
                "POST",
                "/edit",
                body=upload_body(
                    [
                        self.reference.read_bytes(),
                        self.a.read_bytes(),
                        self.b.read_bytes(),
                    ]
                ),
                headers={
                    "X-Editor-Token": token,
                    "Content-Type": "application/octet-stream",
                },
            )
            response = conn.getresponse()
            result = json.loads(response.read())
            self.assertEqual(response.status, 200, result)
            self.assertEqual(result["profile"]["cuts"], 2)
            self.assertEqual(result["profile"]["footage_used"], 2)
            saved = out / result["video"].split("/")[-1]
            self.assert_timeline(saved)
            conn.request("GET", result["video"], headers={"Range": "bytes=0-15"})
            response = conn.getresponse()
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), saved.read_bytes()[:16])
            audio = self.ff(
                "-i",
                str(saved),
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "-ar",
                "8000",
                "-ac",
                "1",
                "-",
            )
            samples = struct.unpack(f"<{len(audio) // 2}h", audio)
            # Source is audible somewhere and includes silence when a soundless shot is used.
            windows = [samples[i : i + 800] for i in range(0, len(samples) - 800, 800)]
            self.assertTrue(any(max(w) > 300 for w in windows))
            self.assertTrue(any(max(w) < 50 for w in windows))
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=3)

    def test_url_job_passes_only_reference_to_downloader(self):
        url = "https://www.tiktok.com/t/Za1b2C3/"
        out = self.root / "url-exports"
        server = EditorServer(0, out)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
            self.addCleanup(conn.close)
            with patch(
                "tiktok_engine.personal.download_reference", return_value=self.reference
            ) as download:
                conn.request(
                    "POST",
                    "/edit",
                    body=upload_body(
                        [self.a.read_bytes(), self.b.read_bytes()],
                        reference_url=url,
                        soundtrack="silent",
                    ),
                    headers={
                        "X-Editor-Token": server.token,
                        "Content-Type": "application/octet-stream",
                    },
                )
                response = conn.getresponse()
                result = json.loads(response.read())
            self.assertEqual(response.status, 200, result)
            self.assertEqual(download.call_args.args[0], url)
            saved = out / result["video"].split("/")[-1]
            self.assert_timeline(saved)
            no_audio = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a",
                    "-show_entries",
                    "stream=index",
                    "-of",
                    "csv=p=0",
                    str(saved),
                ]
            )
            self.assertEqual(no_audio, b"")
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
