import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tiktok_engine.personal import read_job
from tiktok_engine.personal_edit import EditError, Media, create_edit
from tiktok_engine.personal_trip import capture_order, trip_lengths, assert_coverage, window_starts
from tests_personal.test_personal import upload_body


class TripPlanTests(unittest.TestCase):
    def test_132_sources_cover_all_and_duration_comes_from_footage(self):
        capacities = [7, 18, 45, 120, 300, 900] * 22
        indices, lengths = trip_lengths(capacities, [12, 36, 20, 9, 18])
        self.assertEqual(len(indices), 132)
        self.assertTrue(all(7 <= n <= c for n, c in zip(lengths, capacities)))
        self.assertGreater(sum(lengths), 60 * 30)
        self.assertLessEqual(sum(lengths), 180 * 30)
        self.assertLess(sum(lengths), sum(capacities))
        self.assertNotEqual(sum(lengths), sum([12, 36, 20, 9, 18]))
        self.assertGreater(len(set(lengths)), 3)
        self.assertEqual(sum(trip_lengths([900] * 160, [12, 36, 20])[1]), 180 * 30)

    def test_capture_order_and_chapters(self):
        def media(stamp):
            return Media(Path("fake.mov"), 2, 90, 160, False, stamp)
        sources = [media("2026-03-21T12:00:00Z"), media("2026-03-20T12:00:00Z"),
                   media("2026-03-20T12:10:00Z")]
        self.assertEqual(capture_order(sources), ([1, 2, 0], "capture_time", [1, 1, 2]))
        self.assertEqual(capture_order([sources[0], media(None)])[1], "upload_order")

    def test_coverage_detects_omissions_duplicates_and_invalid_bounds(self):
        result = assert_coverage([1, 3], [(1, 10), (0, 0)], [15, 9], [30, 60], 3,
                                 [{"source": 2, "reason": "too_short"}])
        self.assertEqual([r["source"] for r in result], [3, 1])
        self.assertEqual(result[-1]["output_end_frame"], 24)
        for picks in ([(0, 0)], [(0, 0), (0, 10)], [(0, 0), (1, 200)]):
            with self.assertRaises(EditError):
                assert_coverage([1, 3], picks, [15, 9], [30, 60], 3,
                                [{"source": 2, "reason": "too_short"}])
        with self.assertRaises(EditError):
            assert_coverage([1, 3], [(0, 0), (1, 1)], [10, 10], [30, 60], 3, [])

    def test_window_candidates_do_not_cross_detected_cuts(self):
        starts = window_starts(200, 30, [55, 110])
        self.assertTrue(starts)
        self.assertTrue(all(not any(s < c < s+30 for c in (55,110)) for s in starts))

    def test_browser_manifest_accepts_full_trip_and_rejects_fixed_target(self):
        with tempfile.TemporaryDirectory() as folder:
            body = upload_body([b"a", b"b"], duration_mode="full_trip")
            opts, _ = read_job(io.BytesIO(body), len(body), Path(folder))
            self.assertEqual(opts["duration_mode"], "full_trip")
        with tempfile.TemporaryDirectory() as folder:
            body = upload_body([b"a", b"b"], duration_mode="full_trip", duration_seconds=12)
            with self.assertRaises(EditError):
                read_job(io.BytesIO(body), len(body), Path(folder))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class TripRenderTests(unittest.TestCase):
    def test_full_trip_renderer_preserves_all_usable_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = root / "ref.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i",
                            "testsrc2=s=160x90:r=30:d=1.2","-an","-c:v","libx264",str(reference)],check=True)
            footage = []
            for i, tone in enumerate(("red","green","blue","yellow","purple")):
                path = root / f"source-{i}.mp4"
                subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i",
                                f"color={tone}:s=90x160:r=30:d={0.2 if i == 2 else 3}",
                                "-metadata",f"creation_time=2026-03-20T12:0{4-i}:00Z",
                                "-an","-c:v","libx264",str(path)],check=True)
                footage.append(path)
            bad = root/"bad.mp4"
            bad.write_bytes(b"invalid")
            footage.insert(1,bad)
            out = root/"full.mp4"
            report = create_edit(reference, footage, out, duration_mode="full_trip",
                                 soundtrack="silent", color_match=False, design_match=False)
            coverage = report["source_coverage"]
            self.assertEqual(coverage["status"], "complete")
            self.assertEqual(coverage["usable_sources"], 5)
            self.assertEqual([x["source"] for x in coverage["excerpts"]], [6,5,4,3,1])
            tiny = next(x for x in coverage["excerpts"] if x["source"] == 4)
            self.assertEqual(tiny["source_end_frame"] - tiny["source_start_frame"], 6)
            self.assertEqual(coverage["skipped"], [{"source":2,"reason":"unreadable_media"}])
            self.assertEqual((report["width"],report["height"]),(90,160))
            self.assertGreater(report["duration"],report["reference_duration"])
            self.assertTrue(out.exists())
            self.assertEqual(bad.read_bytes(),b"invalid")
