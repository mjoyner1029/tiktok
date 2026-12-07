import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tiktok_engine.personal_edit import create_edit
from tiktok_engine.personal_filmcraft import (
    estimate_grade,
    linear_mix,
    wipe_mask,
    write_grade_lut,
)
from tiktok_engine.personal_style import (
    H,
    Motion,
    Transition,
    Viewfinder,
    W,
    _effects,
    analyze_boundaries,
    decode,
    measure_motion,
    motion_filter,
    ranges,
    render_viewfinder,
    viewfinder_geometry,
)


def ground_truth():
    y, x = np.indices((H, W))
    a = np.stack(
        [
            55 + 100 * ((x // 12) % 2),
            70 + 60 * ((y // 11) % 2),
            110 + 45 * ((y // 11) % 2),
        ],
        axis=-1,
    ).astype(np.uint8)
    b = np.stack(
        [80 + 75 * ((y // 7) % 2), 95 + 18 * ((x // 8) % 2), 45 + 140 * ((y // 5) % 2)],
        axis=-1,
    ).astype(np.uint8)
    return a, b


class StyleFixtures(unittest.TestCase):
    def test_hard_cut_is_not_a_dissolve(self):
        a, b = ground_truth()
        data = np.stack([a] * 24 + [255 - b] * 24)
        actual = analyze_boundaries(data, [24])
        self.assertEqual(actual, [Transition(24, "hard_cut")])

    def test_dissolve_can_be_found_without_a_cut_hint(self):
        a, b = ground_truth()
        mix = [cv2.addWeighted(a, 1 - p, b, p, 0) for p in np.linspace(0, 1, 19)]
        data = np.stack([a] * 24 + mix + [b] * 24)
        actual = analyze_boundaries(data, [])
        self.assertEqual(len(actual), 1, actual)
        self.assertEqual(actual[0].kind, "dissolve")
        self.assertLessEqual(abs(actual[0].frame - 33), 2)

    def test_flash_merges_two_detector_hits(self):
        a, b = ground_truth()
        data = np.stack([a] * 24 + [np.full_like(a, 249)] + [b] * 24)
        events = analyze_boundaries(data, [24, 25])
        self.assertEqual([(t.kind, t.frame) for t in events], [("white_flash", 24)])

    def test_near_black_dip_and_directional_blur_change_pixels(self):
        a, b = ground_truth()
        dark = analyze_boundaries(np.stack([a] * 24 + [a * 0] + [b] * 24), [24, 25])
        self.assertEqual(dark[0].kind, "dip_to_black")
        mixed = list(_effects([a] * 3 + [b] * 3, 3, dark[0]))
        self.assertLess(mixed[3].mean(), b.mean() * 0.75)
        whip = list(
            _effects(
                [a] * 3 + [b] * 3, 3, Transition(3, "whip_blur", 3, 3, 0.75, "right")
            )
        )
        self.assertGreater(float(cv2.absdiff(whip[2], a).mean()), 6)

    def test_coherent_push_in_detected_on_textured_frames(self):
        rng = np.random.default_rng(42)
        first = rng.integers(10, 230, (H, W), dtype=np.uint8)
        seq = []
        for scale in np.linspace(1, 1.15, 30):
            transform = cv2.getRotationMatrix2D((W / 2, H / 2), 0, scale)
            image = cv2.warpAffine(
                first, transform, (W, H), borderMode=cv2.BORDER_REFLECT_101
            )
            seq.append(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
        motion = measure_motion(np.stack(seq))
        self.assertGreater(motion.zoom, 0.06)
        self.assertAlmostEqual(motion.x, 0, delta=0.035)
        self.assertIn("zoompan", motion_filter(motion, 128, 72, 30))
        self.assertEqual(measure_motion(np.stack([seq[0]] * 30)), Motion())

    def test_paired_viewfinder_detected_only_on_changing_backgrounds(self):
        rng = np.random.default_rng(19)
        frames = []
        for _ in range(20):
            raw = rng.integers(20, 175, (12, 20), dtype=np.uint8)
            im = cv2.resize(raw, (384, 216), interpolation=cv2.INTER_LINEAR)
            cv2.putText(
                im, "REC", (49, 111), cv2.FONT_HERSHEY_DUPLEX, 0.40, 250, 1, cv2.LINE_AA
            )
            cv2.putText(
                im,
                "CITY",
                (303, 111),
                cv2.FONT_HERSHEY_DUPLEX,
                0.40,
                250,
                1,
                cv2.LINE_AA,
            )
            frames.append(im)
        layout = viewfinder_geometry(np.stack(frames))
        self.assertIsNotNone(layout)
        self.assertAlmostEqual(layout.y, 0.49, delta=0.03)
        self.assertIsNone(viewfinder_geometry(np.stack([frames[0]] * 20)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hud.png"
            render_viewfinder(layout, "LOCAL", 384, 216, path)
            png = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertGreater(np.count_nonzero(png[:, :, 3]), 80)
            self.assertEqual(png[8, 8, 3], 0)

    def test_color_fit_is_bounded_and_reduces_measured_error(self):
        a, _ = ground_truth()
        warmer = np.clip(a.astype(np.int16) + [25, 14, -18], 0, 255).astype(np.uint8)
        self.assertIsNone(estimate_grade(np.stack([a]), np.stack([a])))
        grade = estimate_grade(np.stack([warmer]), np.stack([a]))
        self.assertIsNotNone(grade)
        self.assertLess(grade.distance_after, grade.distance_before)
        self.assertLessEqual(float(np.abs(grade.offsets).max()), 0.111)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "match.cube"
            write_grade_lut(grade, path, size=5)
            lines = path.read_text().splitlines()
            self.assertEqual(lines[0], "LUT_3D_SIZE 5")
            self.assertEqual(len(lines), 126)
            self.assertTrue(np.all(np.isfinite(np.loadtxt(path, skiprows=1))))

    def test_wipe_mask_and_linear_composite(self):
        a = np.zeros((H, W, 3), dtype=np.uint8)
        b = np.full_like(a, 255)
        self.assertAlmostEqual(float(linear_mix(a, b, 0.5).mean()), 188, delta=1)
        for direction, incoming, outgoing in [
            ("right", (H // 2, 9), (H // 2, W - 10)),
            ("left", (H // 2, W - 10), (H // 2, 9)),
            ("down", (9, W // 2), (H - 10, W // 2)),
            ("up", (H - 10, W // 2), (9, W // 2)),
        ]:
            mask = wipe_mask(W, H, direction, 0.5)
            image = linear_mix(a, b, mask)
            self.assertGreater(float(image[incoming].mean()), 250)
            self.assertLess(float(image[outgoing].mean()), 2)
            self.assertTrue(
                np.all(linear_mix(a, b, wipe_mask(W, H, direction, 0)) == a)
            )
            self.assertTrue(
                np.all(linear_mix(a, b, wipe_mask(W, H, direction, 1)) == b)
            )

    def test_spatial_wipes_found_without_scene_cut_hint(self):
        a, b = ground_truth()
        b = 255 - b
        for direction in ("left", "right", "up", "down"):
            mix = [
                linear_mix(a, b, wipe_mask(W, H, direction, p))
                for p in np.linspace(0, 1, 19)
            ]
            seq = np.stack([a] * 20 + mix + [b] * 20)
            events = analyze_boundaries(seq, [])
            self.assertEqual(len(events), 1, (direction, events))
            self.assertEqual(
                (events[0].kind, events[0].direction), ("directional_wipe", direction)
            )
            self.assertLessEqual(abs(events[0].frame - 29), 3)

    def test_transition_windows_do_not_overlap(self):
        windows = ranges(
            [Transition(30, "dissolve", 9, 10), Transition(38, "white_flash", 3, 4)], 90
        )
        self.assertEqual(len(windows), 2)
        self.assertLessEqual(windows[0][1], windows[1][0])


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg not installed"
)
class RenderFixtures(unittest.TestCase):
    def test_overlay_preserves_frame_count_and_audio(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "camera.mp4"
            reference, output = root / "reference.mp4", root / "styled.mp4"
            for target, length in [(reference, 1.7), (source, 2.8)]:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=blue:s=128x72:r=30:d={length}",
                        "-f",
                        "lavfi",
                        "-i",
                        f"sine=sample_rate=48000:duration={length}",
                        "-c:v",
                        "libx264",
                        "-c:a",
                        "aac",
                        str(target),
                    ],
                    check=True,
                )
            with patch(
                "tiktok_engine.personal_style.detect_viewfinder",
                return_value=Viewfinder(0.12, 0.88, 0.5, 0.07, True, True),
            ):
                profile = create_edit(
                    reference, [source], output, viewfinder_label="LOCAL"
                )
            self.assertEqual(profile["style"]["viewfinder"]["label"], "LOCAL")
            frames = decode(output, 0, 55)
            self.assertEqual(len(frames), 51)
            self.assertGreater(np.count_nonzero(frames[20, :, :, 0] > 165), 15)
            audio = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "csv=p=0",
                    str(output),
                ]
            )
            self.assertIn(b"aac", audio)

    def test_detected_wipe_renders_spatially_and_keeps_timing(self):
        a, b = ground_truth()
        b = 255 - b
        mix = [
            linear_mix(a, b, wipe_mask(W, H, "right", p)) for p in np.linspace(0, 1, 19)
        ]
        ref_frames = np.stack([a] * 20 + mix + [b] * 20)
        with tempfile.TemporaryDirectory(prefix="test style with spaces ") as tmp:
            root = Path(tmp)
            reference, output = root / "reference.mp4", root / "output.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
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
                input=ref_frames.tobytes(),
                check=True,
            )
            sources = [root / "red.mp4", root / "blue.mp4"]
            for color, path in zip(("red", "blue"), sources):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-nostdin",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color={color}:s={W}x{H}:r=30:d=1.5",
                        "-c:v",
                        "libx264",
                        str(path),
                    ],
                    check=True,
                )
            profile = create_edit(reference, sources, output, soundtrack="silent")
            transitions = profile["style"]["transitions"]
            self.assertEqual(
                [(t["type"], t["direction"], t["rendered"]) for t in transitions],
                [("directional_wipe", "right", "approximated")],
            )
            self.assertTrue(
                any(
                    s["grade"] in {"Reference tone curve and palette match", "FilmCraft tonal match"}
                    for s in profile["style"]["shots"]
                )
            )
            images = decode(output, 0, len(ref_frames) + 5)
            self.assertEqual(len(images), len(ref_frames))
            frame = images[round(transitions[0]["time"] * 30)]
            # At the wipe midpoint, each side is a different original source.
            self.assertGreater(
                float(cv2.absdiff(frame[:, : W // 4], frame[:, -W // 4 :]).mean()), 45
            )

    def test_render_applies_flash_and_dissolve_inside_same_timeline(self):
        a, b = ground_truth()
        mixed = [cv2.addWeighted(b, 1 - p, a, p, 0) for p in np.linspace(0, 1, 19)]
        ref_frames = np.stack(
            [a] * 24 + [np.full_like(a, 252)] + [b] * 19 + mixed + [a] * 27
        )
        num_frames = len(ref_frames)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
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
                input=ref_frames.tobytes(),
                check=True,
            )
            sources = [root / "red.mp4", root / "blue.mp4", root / "green.mp4"]
            for color, path in zip(("red", "blue", "green"), sources):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-nostdin",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color={color}:s={W}x{H}:r=30:d=2",
                        "-c:v",
                        "libx264",
                        str(path),
                    ],
                    check=True,
                )
            output = root / "output.mp4"
            profile = create_edit(
                reference, sources, output, soundtrack="silent", color_match=False
            )
            self.assertAlmostEqual(profile["duration"], num_frames / 30)
            effects = {
                t["type"]: t
                for t in profile["style"]["transitions"]
                if t["rendered"] == "approximated"
            }
            self.assertEqual(set(effects), {"white_flash", "dissolve"})
            frames = decode(output, 0, num_frames + 3)
            self.assertEqual(len(frames), num_frames)
            peak = round(effects["white_flash"]["time"] * 30)
            self.assertGreater(
                max(frames[peak - 1].mean(), frames[peak].mean()),
                frames[peak - 4].mean() + 60,
            )
            center = round(effects["dissolve"]["time"] * 30)
            center_rgb = frames[center].mean(axis=(0, 1))
            # Interior is a composite of two differently colored original sources.
            self.assertGreater(sum(center_rgb > 22), 1, center_rgb)
            self.assertLess(
                float(cv2.absdiff(frames[center], frames[center - 1]).mean()), 70
            )
