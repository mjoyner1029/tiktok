from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tiktok_engine.personal_cadence import Emphasis, sample
from tiktok_engine.personal_edit import _adapt_plan, _allocate_cadence, create_edit
from tiktok_engine.personal_style import H, W, Transition, decode


class CadenceTest(unittest.TestCase):
    def test_preserves_standout_edit_without_reordering_the_montage(self):
        ordinary, _ = _allocate_cadence([15] * 10, 75, 5)
        self.assertNotIn(1, ordinary)
        weights = [Emphasis(1.0 if i == 1 else 0) for i in range(10)]
        chosen, lengths = _allocate_cadence([15] * 10, 75, 5, emphasis=weights)
        self.assertIn(1, chosen)
        self.assertEqual((chosen[0], chosen[-1]), (0, 9))
        self.assertEqual(chosen, sorted(set(chosen)))
        self.assertEqual(sum(lengths), 75)

    def test_preserves_both_sides_of_a_matched_transition(self):
        weights = [Emphasis(join=1.4 if i == 4 else 0) for i in range(9)]
        indices = sample(5, weights)
        self.assertIn(3, indices)
        self.assertEqual(indices[indices.index(3) + 1], 4)

    def test_retries_with_unweighted_cadence_before_adding_new_cuts(self):
        lengths = [12, 55, 12, 12, 12, 12, 12, 12, 12]
        emphasis = [Emphasis(2.0 if i == 1 else 0) for i in range(len(lengths))]
        target, indices, result, picks = _adapt_plan(
            "custom", 1.5, lengths, [15, 15, 15], [[0] * 3 for _ in lengths],
            emphasis=emphasis,
        )
        self.assertEqual(target, 45)
        self.assertEqual(len(result), 3)
        self.assertNotIn(1, indices)
        self.assertTrue(all(size <= 15 for size in result))
        self.assertEqual(len({clip for clip, _ in picks}), 3)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_one_frame_accent_is_visible_after_shortening(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, ref, out = (root / f"{name}.mp4" for name in ("source", "ref", "out"))
            frames = np.full((150, H, W, 3), 75, np.uint8)
            frames[20] = 245

            def encode(path, data):
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264",
                     "-pix_fmt", "yuv420p", str(path)],
                    input=data.tobytes(), check=True,
                )

            encode(ref, frames)
            encode(source, np.full_like(frames, 65))
            fixed_cuts = [Transition(i, "hard_cut") for i in range(15, 150, 15)]
            with patch("tiktok_engine.personal_style.analyze_boundaries", return_value=fixed_cuts):
                report = create_edit(
                    ref, [source], out, soundtrack="silent", color_match=False,
                    design_match=False, duration_mode="custom", duration_seconds=2.5,
                )
            actual = decode(out, 0, 80)
            self.assertEqual(len(actual), 75)
            self.assertEqual(report["style"]["cadence"]["rendered_flash_pulses"], 1)
            peak = round(report["style"]["flash_times"][0] * 30)
            self.assertGreater(float(actual[peak].mean() - actual[peak-1].mean()), 75)
            self.assertLess(float(actual[peak+1].mean()), 75)
