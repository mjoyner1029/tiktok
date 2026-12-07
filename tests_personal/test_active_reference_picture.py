import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tiktok_engine.personal_edit import _detect_cuts, _probe, create_edit
from tiktok_engine.personal_references import _active_picture, analyze
from tiktok_engine.personal_style import H, W


class ActivePictureTests(unittest.TestCase):
    def test_ignores_sparse_title_in_a_persistent_border(self):
        frames = np.zeros((30, H, W, 3), np.uint8)
        frames[:, 24:48] = 110
        frames[:, 16, 47:81] = 250
        self.assertEqual(_active_picture(frames), (0, 24/H, 1, 48/H))
        self.assertIsNone(_active_picture(np.full_like(frames, 50)))
        self.assertIsNone(_active_picture(np.zeros_like(frames)))

    def test_does_not_mistake_one_dark_edge_for_letterbox(self):
        frames = np.full((30, H, W, 3), 130, np.uint8)
        frames[:, :23] = 0
        self.assertIsNone(_active_picture(frames))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_letterbox_cuts_are_detected_without_changing_export_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, footage, out = (root/f"{name}.mp4" for name in ("ref", "footage", "out"))
            # The active part occupies a fifth of the video height.
            # Most of the canvas never changes, just as on a letterboxed post.
            sequence = np.zeros((90, 320, 180, 3), np.uint8)
            for index in range(6):
                frame = np.full((64, 180, 3), 210, np.uint8)
                if index % 2:
                    frame[:, 80:] = 30
                else:
                    frame[:, :90] = 25
                sequence[index*15:(index+1)*15, 128:192] = frame
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", "180x320", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                 "yuv420p", str(ref)],
                input=sequence.tobytes(), check=True,
            )
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                 "testsrc2=s=120x214:r=30:d=4.5", "-c:v", "libx264", str(footage)],
                check=True,
            )
            plain = _detect_cuts(ref, .3)
            result = analyze([_probe(ref)], .3, _detect_cuts)
            self.assertIsNotNone(result.active_areas[0])
            self.assertGreater(result.reference_cuts[0], len(plain))
            report = create_edit(ref, [footage], out, frame_shape="footage",
                soundtrack="silent", design_match=False, duration_mode="auto")
            self.assertTrue(report["references"][0]["analyzed_active_picture"])
            self.assertEqual((report["width"], report["height"]), (120, 214))
            self.assertGreater(report["cuts"], 1)
