from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from tiktok_engine.personal_edit import create_edit, _frame_count, _continuous_assignments
from tiktok_engine.personal_style import Transition
from tiktok_engine.personal_direction import _internal_jump, _shot_cost, ShotCue
from tiktok_engine.personal_rhythm import RATE, audio_onsets, snap_cuts, supported


class RhythmTests(unittest.TestCase):
    def test_detects_audio_attacks_without_inventing_a_grid(self):
        signal = np.zeros(5 * RATE, dtype=np.int16)
        expected = [16, 32, 46, 68, 85, 111, 130]
        for t in expected:
            i = round(t * RATE / 30)
            n = np.arange(250)
            signal[i:i+250] = (24000 * np.exp(-n/70) * np.sin(n * 0.3)).astype(np.int16)
        measured = audio_onsets(signal)
        self.assertEqual(len(measured), len(expected))
        self.assertTrue(all(abs(a-b) <= 1 for a,b in zip(measured, expected)), measured)
        self.assertTrue(supported(expected, measured, 150))
        self.assertFalse(supported([t + 5 for t in expected], measured, 150))
        self.assertEqual(audio_onsets(signal * 0), [])

    def test_snapping_is_bounded_and_keeps_duration_fixed(self):
        self.assertEqual(snap_cuts([20, 20, 20, 20], [21, 38, 62], 7, 58), [21, 17, 22, 20])
        self.assertEqual(snap_cuts([7, 7, 7], [6, 15], 7, 21), [7, 7, 7])


    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_selected_reference_audio_nudges_cuts_without_changing_export_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, raw, track, out = [root / name for name in ("ref.mp4", "raw.mp4", "clicks.wav", "out.mp4")]
            cuts = list(range(15, 135, 15))
            samples = np.zeros(round(4.5 * RATE), dtype="<i2")
            n = np.arange(250)
            burst = (24000 * np.exp(-n / 70) * np.sin(n * 0.3)).astype("<i2")
            for c in cuts:
                i = round(c * RATE / 30)
                samples[i:i+250] = burst
            with wave.open(str(track), "wb") as handle:
                handle.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                handle.writeframes(samples.tobytes())
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                 "testsrc2=s=128x72:r=30:d=4.5", "-c:v", "libx264", str(raw)],
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(raw), "-i", str(track),
                 "-c:v", "copy", "-c:a", "aac", str(ref)], check=True,
            )
            with patch("tiktok_engine.personal_style.analyze_boundaries",
                       return_value=[Transition(i, "hard_cut") for i in cuts]):
                report = create_edit(
                    ref, [raw], out, soundtrack="reference", duration_mode="custom",
                    duration_seconds=3.05, design_match=False, color_match=False,
                )
            self.assertEqual(report["style"]["audio_rhythm"]["status"], "reference_sync")
            self.assertGreater(report["style"]["audio_rhythm"]["adjusted_cuts"], 1)
            self.assertEqual(_frame_count(out), 92)


class InternalCutTests(unittest.TestCase):
    def test_packs_windows_inside_distinct_scenes_when_footage_allows(self):
        marks = [[12, 27]]
        sizes = [10, 12, 17]
        picks = _continuous_assignments(sizes, [45], [[0]]*3, marks)
        self.assertIsNotNone(picks)
        self.assertTrue(all(
            not any(offset < cut < offset + size for cut in marks[source])
            for (source, offset), size in zip(picks, sizes)
        ))
        self.assertIsNone(_continuous_assignments([20, 18], [45], [[0], [0]], marks))

    def test_persistent_change_costs_more_than_a_flash(self):
        images = np.full((14, 32, 64), 50, np.uint8)
        cut = images.copy()
        cut[7:] = 145
        flash = images.copy()
        flash[7] = 230
        self.assertGreater(_internal_jump(cut), 0.9)
        self.assertEqual(_internal_jump(flash), 0)
        self.assertEqual(_internal_jump(images), 0)
        target = ShotCue(.4, .4, .4)
        interrupted = ShotCue(.4, .4, .4, internal_jump=_internal_jump(cut))
        self.assertGreater(_shot_cost(target, interrupted), _shot_cost(target, target) + .5)
