import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from test_personal import upload_body

from tiktok_engine.personal import EditorServer
from tiktok_engine.personal_edit import create_edit
from tiktok_engine.personal_style import (
    _BUNDLED_FONT,
    H,
    Viewfinder,
    W,
    decode,
    find_flash_pulses,
    gray,
    render_viewfinder,
)


class ReferenceLookTests(unittest.TestCase):
    def test_flash_detector_finds_one_frame_exposure_peak(self):
        dark = np.full((H, W, 3), 60, np.uint8)
        peak = np.full_like(dark, 190)
        seq = np.stack([dark] * 12 + [peak] + [dark] * 12)
        self.assertEqual(list(find_flash_pulses(seq)), [12])
        self.assertFalse(find_flash_pulses(np.stack([dark] * 12 + [peak] * 12)))

    def test_viewfinder_matches_measured_width_and_uses_real_font(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = []
            for size in (0.06, 0.10):
                file = Path(tmp) / f"{size}.png"
                layout = Viewfinder(
                    0.14, 0.86, 0.5, 0.04, False, False, left_width=size
                )
                family = render_viewfinder(layout, "BAPE IN THE BAY", 1280, 720, file)
                self.assertIn("Archivo Black", family)
                pixels = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
                _, xs = np.where(pixels[:, :640, 3] > 120)
                results.append(np.ptp(xs))
            self.assertGreater(results[1], results[0] * 1.3)


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required"
)
class ReferenceSwapTests(unittest.TestCase):
    def test_two_references_same_footage_custom_font_and_portrait(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wide, solid, a, b = (root / f"{x}.mp4" for x in ("wide", "solid", "a", "b"))
            for args in [
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "color=black:s=120x68:r=30:d=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=white:s=120x68:r=30:d=1",
                    "-filter_complex",
                    "[0:v][1:v]concat=n=2:v=1:a=0",
                    str(wide),
                ],
                ["-f", "lavfi", "-i", "color=green:s=120x68:r=30:d=2", str(solid)],
                ["-f", "lavfi", "-i", "color=orange:s=68x120:r=30:d=3", str(a)],
                ["-f", "lavfi", "-i", "color=blue:s=68x120:r=30:d=3", str(b)],
            ]:
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-y", "-v", "error", *args], check=True
                )
            out = root / "exports"
            server = EditorServer(0, out)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            reports = []
            try:
                for ref in (wide, solid):
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=35)
                    body = upload_body(
                        [p.read_bytes() for p in (ref, a, b, _BUNDLED_FONT)],
                        soundtrack="silent",
                        frame_shape="footage",
                        has_overlay_font=True,
                        viewfinder_label="BAPE IN THE BAY",
                    )
                    with patch(
                        "tiktok_engine.personal_style.detect_viewfinder",
                        return_value=Viewfinder(0.12, 0.88, 0.50, 0.045, True, True),
                    ):
                        conn.request(
                            "POST",
                            "/edit",
                            body,
                            {
                                "X-Editor-Token": server.token,
                                "Content-Type": "application/octet-stream",
                            },
                        )
                        response = conn.getresponse()
                        payload = json.loads(response.read())
                    conn.close()
                    self.assertEqual(response.status, 200, payload)
                    actual = payload["profile"]
                    self.assertEqual((actual["width"], actual["height"]), (68, 120))
                    self.assertIn(
                        "Archivo Black", actual["style"]["viewfinder"]["font"]
                    )
                    self.assertEqual(
                        actual["style"]["viewfinder"]["font_match"], "supplied font"
                    )
                    self.assertEqual(
                        actual["style"]["viewfinder"]["label"], "BAPE IN THE BAY"
                    )
                    reports.append(actual["reference_cuts"])
                self.assertEqual(reports, [1, 0])
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=3)

    def test_exposure_flash_is_visible_in_the_export_at_the_planned_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference, footage, out = (
                root / f"{x}.mp4" for x in ("ref", "source", "out")
            )
            frame = np.full((H, W, 3), 60, np.uint8)
            seq = np.stack([frame] * 17 + [np.full_like(frame, 190)] + [frame] * 27)
            ff = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
            subprocess.run(
                [
                    *ff,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{W}x{H}",
                    "-r",
                    "30",
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(reference),
                ],
                input=seq.tobytes(),
                check=True,
            )
            subprocess.run(
                [
                    *ff,
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=blue:s={W}x{H}:r=30:d=2",
                    str(footage),
                ],
                check=True,
            )
            with patch("tiktok_engine.personal_edit._detect_cuts", return_value=[]):
                result = create_edit(
                    reference, [footage], out, soundtrack="silent", color_match=False
                )
            self.assertEqual(result["cuts"], 0)
            self.assertEqual(result["style"]["flash_times"], [round(17 / 30, 3)])
            image = gray(decode(out, 0, 45))
            self.assertGreater(float(image[17].mean()), float(image[16].mean()) + 50)
            self.assertEqual(len(image), 45)
