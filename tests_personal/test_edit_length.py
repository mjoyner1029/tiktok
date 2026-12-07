import io
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

from test_personal import upload_body

from tiktok_engine.personal import EditorServer, read_job
from tiktok_engine.personal_edit import (
    EditError,
    _adapt_plan,
    _allocate_cadence,
    _target_frames,
)


class DurationPlanTests(unittest.TestCase):
    def test_auto_uses_footage_not_original_duration(self):
        self.assertEqual(_target_frames("auto", None, 443, [300, 300]), 400)
        self.assertEqual(_target_frames("auto", None, 30, [3600]), 1800)
        self.assertEqual(_target_frames("match", None, 443, [300, 300]), 443)

    def test_shorter_and_longer_preserve_cadence_not_just_stretched_shots(self):
        indices, shots = _allocate_cadence([10, 30, 20], 120, 6)
        self.assertEqual(indices, [0, 1, 2, 0, 1, 2])
        self.assertEqual(shots, [10, 30, 20, 10, 30, 20])
        indices, shots = _allocate_cadence([12, 30, 18, 20], 40, 2)
        self.assertEqual(indices, [0, 3])
        self.assertEqual(shots, [15, 25])
        _, shots = _allocate_cadence([7, 75], 24, 2)
        self.assertEqual(shots, [7, 17])

    def test_fragmented_footage_can_fit_a_new_target_without_repeat(self):
        slots = [13] * 5
        total, _, lengths, selected = _adapt_plan("custom", 2, [99], slots, [[0] * 5])
        self.assertEqual(total, 60)
        self.assertEqual(sum(lengths), 60)
        self.assertGreater(len(lengths), 1)
        self.assertEqual(len({src for src, _ in selected}), 5)
        for (src, start), n in zip(selected, lengths):
            self.assertLessEqual(start + n, slots[src])

    def test_custom_target_must_fit_and_validation_rejects_invalid_values(self):
        with self.assertRaisesRegex(EditError, "needs more footage"):
            _target_frames("custom", 30, 150, [140, 140])
        for bad in (
            {"duration_mode": "custom", "duration_seconds": float("inf")},
            {"duration_mode": "custom", "duration_seconds": True},
            {"duration_mode": "auto", "duration_seconds": 12},
            {"duration_mode": []},
        ):
            body = upload_body([b"a", b"b"], **bad)
            with tempfile.TemporaryDirectory() as directory, self.assertRaises(
                EditError
            ):
                read_job(io.BytesIO(body), len(body), Path(directory))


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required"
)
class DurationHTTPTests(unittest.TestCase):
    def test_browser_request_renders_shorter_auto_and_longer_custom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference, a, b = (root / (s + ".mp4") for s in ("ref", "a", "b"))
            commands = [
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "color=black:s=96x72:r=30:d=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=white:s=96x72:r=30:d=1",
                    "-filter_complex",
                    "[0:v][1:v]concat=n=2:v=1:a=0",
                    str(reference),
                ],
                ["-f", "lavfi", "-i", "color=orange:s=96x72:r=30:d=2.8", str(a)],
                ["-f", "lavfi", "-i", "color=blue:s=96x72:r=30:d=2.8", str(b)],
            ]
            for args in commands:
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True
                )
            output = root / "exports"
            server = EditorServer(0, output)
            background = threading.Thread(target=server.serve_forever, daemon=True)
            background.start()
            try:
                for mode, target, frames in (
                    ("custom", 1.2, 36),
                    ("auto", None, 112),
                    ("custom", 4.1, 123),
                    ("match", None, 60),
                ):
                    with self.subTest(mode=mode, target=target):
                        conn = HTTPConnection(
                            "127.0.0.1", server.server_port, timeout=35
                        )
                        data = upload_body(
                            [path.read_bytes() for path in (reference, a, b)],
                            duration_mode=mode,
                            duration_seconds=target,
                            soundtrack="silent",
                            color_match=False,
                        )
                        conn.request(
                            "POST",
                            "/edit",
                            data,
                            {
                                "X-Editor-Token": server.token,
                                "Content-Type": "application/octet-stream",
                            },
                        )
                        res = conn.getresponse()
                        response = json.loads(res.read())
                        conn.close()
                        self.assertEqual(res.status, 200, response)
                        meta = response["profile"]
                        self.assertAlmostEqual(meta["reference_duration"], 2)
                        self.assertEqual(meta["duration_mode"], mode)
                        self.assertEqual(round(meta["duration"] * 30), frames)
                        self.assertEqual(round(sum(meta["shot_seconds"]) * 30), frames)
                        self.assertEqual(
                            len(meta["style"]["transitions"]), meta["cuts"]
                        )
                        self.assertTrue(
                            all(
                                0 < t["time"] < meta["duration"]
                                for t in meta["style"]["transitions"]
                            )
                        )
                        video = output / response["video"].split("/")[-1]
                        n = subprocess.check_output(
                            [
                                "ffprobe",
                                "-v",
                                "error",
                                "-select_streams",
                                "v:0",
                                "-count_frames",
                                "-show_entries",
                                "stream=nb_read_frames",
                                "-of",
                                "csv=p=0",
                                str(video),
                            ]
                        )
                        self.assertEqual(int(n), frames)
            finally:
                server.shutdown()
                server.server_close()
                background.join(timeout=3)
