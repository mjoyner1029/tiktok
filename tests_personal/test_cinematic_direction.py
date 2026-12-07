import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from tiktok_engine import personal_direction as direction
from tiktok_engine.personal_edit import FPS
from tiktok_engine.personal_style import H, W, Motion


def image(tight=False):
    canvas = np.full((H, W, 3), 60, np.uint8)
    if tight:
        cv2.rectangle(canvas, (12, 18), (43, 48), (213, 150, 42), -1)
        for y in range(20, 46, 4):
            cv2.line(canvas, (14, y), (40, y), (51, 202, 238), 1)
    else:
        for x in range(6, W - 4, 10):
            for y in range(6, H - 4, 10):
                cv2.rectangle(canvas, (x, y), (x + 4, y + 4), (160, 180, 178), -1)
    return canvas


def repeat(tight, n):
    return np.repeat(image(tight)[None], n, axis=0)


class CinematicDirection(unittest.TestCase):
    def test_features_distinguish_wide_texture_and_compact_detail(self):
        wide = direction.describe(repeat(False, 22), W / H)
        tight = direction.describe(repeat(True, 22), W / H)
        self.assertGreater(tight.scale - wide.scale, 0.35)
        self.assertLess(tight.focus[0], 0.35)
        self.assertEqual(wide.role, "wide composition")
        self.assertEqual(tight.role, "tight detail")

    def test_looks_later_in_same_clip_and_replans_on_new_reference(self):
        refs = [direction.describe(repeat(tight, 30), W / H) for tight in (False, True)]
        sources = [SimpleNamespace(path=Path("coverage.mp4"), width=W, height=H)]

        def decode(_, start, n):
            return repeat(start * FPS >= 70, n)

        with patch.object(direction.style, "decode", side_effect=decode):
            picks = direction.choose_shots(refs, sources, [120], [30, 30], [(0, 0), (0, 30)])
            reverse = direction.choose_shots(refs[::-1], sources, [120], [30, 30], [(0, 0), (0, 30)])
        self.assertLess(picks[0][1], 70)
        self.assertGreaterEqual(picks[1][1], 70)
        self.assertGreaterEqual(reverse[0][1], 70)
        self.assertLess(reverse[1][1], 70)
        self.assertGreaterEqual(abs(picks[0][1] - picks[1][1]), 30)

    def test_can_reorder_coverage_when_source_is_fully_allocated(self):
        refs = [direction.describe(repeat(tight, 30), W / H) for tight in (True, False)]
        sources = [SimpleNamespace(path=Path("coverage.mp4"), width=W, height=H)]
        with patch.object(direction.style, "decode", side_effect=lambda _, t, n: repeat(t >= 1, n)):
            picks = direction.choose_shots(refs, sources, [60], [30, 30], [(0, 0), (0, 30)])
        self.assertEqual(picks, [(0, 30), (0, 0)])

    def test_cuts_reward_reference_scale_change_and_motion_direction(self):
        wide = direction.ShotCue(0.2, 0.25, 0.5, confidence=0.8)
        tight = direction.ShotCue(0.7, 0.25, 0.5, confidence=0.8)
        self.assertLess(
            direction._cut_cost(wide, tight, wide, tight, False),
            direction._cut_cost(wide, tight, tight, wide, False),
        )
        right = direction.ShotCue(0.7, 0.25, 0.5, motion=Motion(x=0.1))
        left = direction.ShotCue(0.7, 0.25, 0.5, motion=Motion(x=-0.1))
        self.assertLess(direction._shot_cost(right, right), direction._shot_cost(right, left))

    def test_portrait_crop_keeps_off_center_focus_visible(self):
        ref = direction.ShotCue(0.7, 0, 0.5, focus=(0.62, 0.55), confidence=0.8)
        src = direction.ShotCue(0.7, 0, 0.5, focus=(0.82, 0.55), confidence=0.8)
        scale = (9 / 16) / (16 / 9)
        left, top = direction.crop_anchor(ref, src, 16 / 9, 9 / 16)
        start = left * (1 - scale)
        self.assertLess(start, src.focus[0])
        self.assertGreater(start + scale, src.focus[0])
        self.assertAlmostEqual(top, 0.5)

    def test_packing_stays_nonoverlapping_deterministically(self):
        rng = random.Random(13)
        lens = [rng.randint(8, 28) for _ in range(14)]
        cap = [sum(lens[::2]) + 20, sum(lens[1::2]) + 25]
        offsets = [0, 0]
        baseline = []
        for i, n in enumerate(lens):
            src = i % 2
            baseline.append((src, offsets[src]))
            offsets[src] += n
        sources = [SimpleNamespace(path=Path(str(i)), width=W, height=H) for i in range(2)]
        refs = [direction.describe(repeat(bool(i % 3), n), W / H) for i, n in enumerate(lens)]
        with patch.object(direction.style, "decode", side_effect=lambda _, t, n: repeat(int(t * 3) % 2, n)):
            picks = direction.choose_shots(refs, sources, cap, lens, baseline)
            self.assertEqual(picks, direction.choose_shots(refs, sources, cap, lens, baseline))
        for src, capacity in enumerate(cap):
            spans = sorted((start, start + n) for (s, start), n in zip(picks, lens) if s == src)
            self.assertTrue(all(0 <= a < b <= capacity for a, b in spans))
            self.assertTrue(all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])))

    def test_rendered_video_has_reference_framing_order(self):
        import shutil
        import subprocess
        import tempfile

        from tiktok_engine.personal_edit import create_edit

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("FFmpeg and FFprobe are required")

        def encode(path, order):
            frames = np.concatenate([repeat(tight, 30) for tight in order])
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", str(path)],
                input=frames.tobytes(), check=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            ref, footage, out = [Path(tmp) / (name + ".mp4") for name in ("ref", "raw", "edit")]
            encode(ref, (True, False))
            encode(footage, (False, True))
            with patch("tiktok_engine.personal_edit._detect_cuts", return_value=[1.0]):
                report = create_edit(ref, [footage], out, soundtrack="silent", color_match=False, design_match=False)
            frames = direction.style.decode(out, 0, 60)
            self.assertEqual(len(frames), 60)
            self.assertEqual(report["style"]["direction"]["changed_from_cadence_plan"], 2)
            self.assertGreater(direction.describe(frames[:30], W/H).scale, 0.5)
            self.assertLess(direction.describe(frames[30:], W/H).scale, 0.32)
