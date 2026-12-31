from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import shutil
import subprocess
import unittest

import numpy as np

from tiktok_engine import personal_color as color
from tiktok_engine.personal_edit import _frame_count, create_edit
from tiktok_engine.personal_style import decode


def ff(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-y", *map(str,args)])


class FrameGateTests(unittest.TestCase):
    def test_count_ignores_ambient_viewing_metadata(self):
        response = json.dumps({"streams": [{"nb_frames": "100", "side_data_list": [
            {"side_data_type": "Ambient viewing environment"},
        ]}]})
        with patch("tiktok_engine.personal_edit._run", return_value=response):
            self.assertEqual(_frame_count(Path("/unused.mp4")), 100)

    def test_can_decode_to_count_when_container_has_no_count(self):
        with patch("tiktok_engine.personal_edit._run", side_effect=[
            '{"streams":[{}]}', '{"streams":[{"nb_read_frames":"72"}]}'
        ]) as command:
            self.assertEqual(_frame_count(Path("/unused.mp4")), 72)
            self.assertIn("-count_frames", command.call_args.args)

    def test_job_isolation_keeps_hdr_from_affecting_later_sdr_exports(self):
        clip = Path("/fixture.mov")

        @color.job_color
        def simulated():
            color.remember(clip, {"color_transfer": "smpte2084", "color_range": "tv"})
            return color.normalize(clip)

        self.assertIn("tonemap=", simulated())
        self.assertEqual(color.normalize(clip), "")

    def test_dolby_vision_hlg_base_layer_has_separate_normalization(self):
        clip = Path("/iphone-fixture.mov")

        @color.job_color
        def simulated(transfer, side_data):
            color.remember(clip, {"color_transfer": transfer,
                                  "side_data_list": side_data})
            return color.normalize(clip)

        dv84 = [{"dv_profile": 8, "dv_bl_signal_compatibility_id": 4}]
        self.assertIn("npl=300,", simulated("arib-std-b67", dv84))
        self.assertIn("npl=300,", simulated("arib-std-b67", [
            {"rotation": -90}, {"dv_profile": "8", "dv_bl_signal_compatibility_id": "4"}
        ]))
        self.assertIn("npl=100,", simulated("arib-std-b67", []))
        self.assertIn("npl=100,", simulated("arib-std-b67", [
            {"dv_profile": 8, "dv_bl_signal_compatibility_id": 1}
        ]))
        self.assertIn("npl=100,", simulated("smpte2084", dv84))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class RenderHDRTests(unittest.TestCase):
    def test_pq_and_hlg_are_converted_to_rec709_in_analysis_and_export(self):
        listing = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"], text=True)
        if color.missing_filters(listing):
            self.skipTest("requires zscale and tonemap")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "sdr.mp4"
            ff("-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=1.5", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", *color.SDR_TAGS, base)
            plain = root / "plain.mp4"
            report = create_edit(base, [base], plain, soundtrack="silent", color_match=False,
                                 design_match=False, duration_mode="custom", duration_seconds=1)
            self.assertEqual(report["style"]["color_pipeline"]["hdr_inputs_converted"], 0)
            expected = decode(plain, 0, 30).astype(np.float32)
            for transfer in ("smpte2084", "arib-std-b67"):
                with self.subTest(transfer=transfer):
                    hdr = root / f"{transfer}.mov"
                    out = root / f"{transfer}-out.mp4"
                    # Create the high-bit-depth fixture with an actual transfer
                    # conversion, not just changed metadata.
                    ff("-i", base, "-vf",
                       "zscale=matrixin=709:transferin=709:primariesin=709:"
                       f"matrix=2020_ncl:transfer={transfer}:primaries=2020:npl=100,format=yuv420p10le",
                       "-an", "-c:v", "ffv1", "-strict", "-2", "-colorspace", "bt2020nc",
                       "-color_trc", transfer, "-color_primaries", "bt2020", hdr)
                    untreated = decode(hdr, 0, 30).astype(np.float32)
                    result = create_edit(base, [hdr], out, soundtrack="silent", frame_shape="footage",
                                         color_match=False, design_match=False, duration_mode="custom",
                                         duration_seconds=1)
                    self.assertEqual(result["style"]["color_pipeline"]["hdr_inputs_converted"], 1)
                    actual = decode(out, 0, 30).astype(np.float32)
                    self.assertEqual(len(actual), 30)
                    self.assertLess(
                        float(np.abs(actual - expected).mean()),
                        0.9 * float(np.abs(untreated - expected).mean()),
                    )
                    data = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                                    "stream=color_transfer", "-of", "json", out])
                    self.assertEqual(json.loads(data)["streams"][0]["color_transfer"], "bt709")
