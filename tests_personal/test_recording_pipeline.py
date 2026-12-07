from collections import Counter
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from test_personal import upload_body
from tiktok_engine.personal import EditorServer, read_job
from tiktok_engine.personal_edit import EditError, _allocate_cadence
from tiktok_engine.personal_references import Beat, _blend
from tiktok_engine.personal_style import Transition, Viewfinder, render_viewfinder

LINKS = ["https://www.tiktok.com/t/ZPNGstU2t/", "https://www.tiktok.com/t/ZPNGGa3o8/"]


class MultipleReferenceTest(unittest.TestCase):
    def test_round_robin_breaks_cross_reference_transitions_only(self):
        a = [Beat((i * 40, (i + 1) * 40), 0, Transition(i * 40, "dissolve")) for i in range(5)]
        b = [Beat((i * 35 + 200, (i + 1) * 35 + 200), 1, Transition(i * 35, "white_flash")) for i in range(4)]
        order = _blend([a, b])
        self.assertEqual([beat.reference for beat in order], [0, 0, 1, 1, 0, 0, 1, 1, 0])
        for previous, current in zip(order, order[1:]):
            if previous.reference != current.reference:
                self.assertIsNone(current.incoming)
            else:
                self.assertIn(current.incoming.kind, ("dissolve", "white_flash"))

    def test_short_edit_keeps_each_style_when_it_has_enough_slots(self):
        owners = [0, 1, 0, 2, 0, 0, 0, 0]
        beats, lengths = _allocate_cadence([15] * len(owners), 45, 3, owners)
        self.assertEqual({owners[i] for i in beats}, {0, 1, 2})
        self.assertEqual(sum(lengths), 45)
        self.assertEqual(beats, sorted(set(beats)))

    def test_validates_every_link_before_copying_any_files(self):
        body = upload_body([b"media"], reference_urls=[LINKS[0], "https://example.com/video"], reference_file_count=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(EditError, "Reference link 2"):
                read_job(BytesIO(body), len(body), root)
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_more_than_four_references(self):
        body = upload_body([b"x"] * 4, reference_urls=LINKS, reference_file_count=3)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(EditError, "at most 4"):
                read_job(BytesIO(body), len(body), Path(tmp))

    def test_optional_text_does_not_change_fixed_recording_marks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout = Viewfinder(.13, .87, .2, .07, False, False)
            for label, name in [("", "blank"), ("BAPE in the Bay", "title")]:
                render_viewfinder(layout, label, 240, 426, root / f"{name}.png", recording=True)
            blank, full = (cv2.imread(str(root / f"{name}.png"), cv2.IMREAD_UNCHANGED) for name in ("blank", "title"))
            red = (blank[:, :, 2] > 220) & (blank[:, :, 1] < 100) & (blank[:, :, 3] > 200)
            self.assertGreater(np.count_nonzero(red), 8)
            self.assertTrue(np.any(blank[:, :20, 3]) and np.any(blank[:, -20:, 3]))
            self.assertTrue(np.array_equal(blank[red], full[red]))
            self.assertTrue(np.array_equal(blank[:, :100], full[:, :100]))
            self.assertGreater(np.count_nonzero(full[:, :, 3]), np.count_nonzero(blank[:, :, 3]))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
    def test_two_urls_drive_one_rotated_portrait_export_and_blank_title_keeps_rec(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_a, ref_b, encoded, footage = (root / f"{name}.mp4" for name in ("a", "b", "encoded", "raw"))
            for path, source in [
                (ref_a, "color=orange:s=160x90:r=30:d=1.5"),
                (ref_b, "color=navy:s=160x90:r=30:d=1.5"),
                (encoded, "color=gray:s=214x120:r=30:d=3,drawbox=x=12:y=36:w=60:h=50:color=white:t=fill"),
            ]:
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, str(path)], check=True)
            display = subprocess.run(
                ["ffmpeg", "-v", "error", "-display_rotation:v:0", "90",
                 "-i", str(encoded), "-map", "0", "-c", "copy", str(footage)],
                capture_output=True,
            )
            if display.returncode:
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", str(encoded), "-map", "0", "-c", "copy",
                     "-metadata:s:v:0", "rotate=90", str(footage)], check=True,
                )
            fetched = []

            def download(link, directory):
                fetched.append((link, directory.name))
                return {LINKS[0]: ref_a, LINKS[1]: ref_b}[link]

            server = EditorServer(0, root / "output")
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=40)
            try:
                body = upload_body([footage.read_bytes()], reference_urls=LINKS, reference_file_count=0, soundtrack="silent", viewfinder_label="")
                with patch("tiktok_engine.personal.download_reference", side_effect=download):
                    conn.request("POST", "/edit", body, {"X-Editor-Token": server.token, "Content-Type": "application/octet-stream"})
                    response = conn.getresponse()
                    result = json.loads(response.read())
                self.assertEqual(response.status, 200, result)
                report = result["profile"]
                self.assertEqual((report["width"], report["height"]), (120, 214))
                self.assertEqual(report["reference_count"], 2)
                self.assertEqual(Counter(s["style_reference"] for s in report["style"]["shots"]), {1: 1, 2: 1})
                self.assertTrue(report["style"]["viewfinder"]["recording_marks"])
                self.assertIsNone(report["style"]["viewfinder"]["label"])
                self.assertEqual([row[0] for row in fetched], LINKS)
                self.assertNotEqual(fetched[0][1], fetched[1][1])
                paths = list((root / "output").glob("*.mp4"))
                self.assertEqual(len(paths), 1)
                vid = cv2.VideoCapture(str(paths[0]))
                try:
                    ok, image = vid.read()
                    self.assertTrue(ok)
                    self.assertEqual(int(vid.get(cv2.CAP_PROP_FRAME_COUNT)), 90)
                finally:
                    vid.release()
                # Rotating the source's left-side white box puts it below
                # the center in the portrait frame. Width/height alone can't
                # distinguish a correctly decoded frame from a stretched one.
                self.assertGreater(float(image[145:194, 40:75].mean()), float(image[42:82, 40:75].mean()) + 20)
                # The recorded dot is visible in the actual MP4, independent of the warm grade.
                upper = image[:image.shape[0] // 4].astype(int)
                self.assertGreater(np.count_nonzero((upper[..., 2] > 165) & (upper[..., 2] - upper[..., 1] > 75)), 5)
            finally:
                conn.close()
                server.shutdown()
                server.server_close()
                worker.join(timeout=3)
