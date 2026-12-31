import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tiktok_engine.personal import read_job
from tiktok_engine.personal_batch import Candidate, choose_pool, quality_score
from tiktok_engine.personal_edit import create_edit, EditError
from tests_personal.test_personal import upload_body


class LargeBatchTests(unittest.TestCase):
    def test_132_sources_get_balanced_deterministic_shortlist(self):
        candidates = [Candidate(i, 90, float(i % 5)) for i in range(132)]
        picked = choose_pool(candidates, 24, 1800)
        self.assertEqual(len(picked), 24)
        self.assertEqual(picked, sorted(set(picked)))
        self.assertEqual(picked, choose_pool(candidates[::-1], 24, 1800))
        self.assertLess(picked[0], 6)
        self.assertGreaterEqual(picked[-1], 126)

    def test_capacity_and_longest_shot_expand_preferred_pool(self):
        candidates = [Candidate(i, 20, 2.) for i in range(30)]
        candidates[29] = Candidate(29, 200, 0.)
        chosen = choose_pool(candidates, 24, 720, 150)
        self.assertIn(29, chosen)
        self.assertGreater(len(chosen), 24)
        self.assertGreaterEqual(sum(candidates[i].frames for i in chosen), 720)

    def test_screen_score_penalizes_clipped_frame(self):
        pattern = np.indices((32, 48)).sum(axis=0) % 5
        valid = np.repeat((90 + pattern * 15).astype(np.uint8)[None, :, :, None], 3, axis=3)
        clipped = np.full_like(valid, 255)
        self.assertGreater(quality_score(valid), quality_score(clipped))

    def test_server_accepts_132_and_rejects_161_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            body = upload_body([b"a"] * 133)
            _, paths = read_job(io.BytesIO(body), len(body), Path(directory))
            self.assertEqual(len(paths), 133)  # reference + 132 source inputs
        with tempfile.TemporaryDirectory() as directory:
            body = upload_body([b"a"] * 162)
            with self.assertRaises(EditError):
                read_job(io.BytesIO(body), len(body), Path(directory))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class LargeBatchRender(unittest.TestCase):
    def test_real_renderer_keeps_original_upload_numbers_and_orientation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.mp4"
            base = root / "portrait.mp4"
            for path, dimensions in [(reference, "160x90"), (base, "90x160")]:
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                f"testsrc2=s={dimensions}:r=30:d=1", "-an", "-c:v",
                                "libx264", "-pix_fmt", "yuv420p", "-y", str(path)], check=True)
            bad = root / "invalid.mp4"
            bad.write_bytes(b"not a video")
            sources = [bad]
            for i in range(25):
                path = root / f"source-{i:02d}.mp4"
                shutil.copyfile(base, path)
                sources.append(path)
            out = root / "out.mp4"
            report = create_edit(reference, sources, out, soundtrack="silent",
                                 frame_shape="footage", framing="fit", color_match=False,
                                 design_match=False, duration_mode="custom", duration_seconds=0.8)
            batch = report["footage_batch"]
            self.assertEqual(batch["uploaded"], 26)
            self.assertEqual(batch["screened"], 25)
            self.assertEqual(batch["shortlisted"], 24)
            self.assertEqual(batch["skipped"], [{"source": 1, "reason": "unreadable_media"}])
            self.assertEqual((report["width"], report["height"]), (90, 160))
            self.assertTrue(all(s["source"] in batch["selected_source_numbers"]
                                for s in report["style"]["shots"]))
            self.assertTrue(out.exists())
            self.assertEqual(bad.read_bytes(), b"not a video")
