import io
import json
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_personal import upload_body
from tiktok_engine import personal_look as look, personal_review as review
from tiktok_engine.personal import EditorServer, read_job
from tiktok_engine.personal_edit import EditError, create_edit, _frame_count
from tiktok_engine.personal_style import decode


class ReviewTests(unittest.TestCase):
    def test_short_shot_is_unmeasured(self):
        res = review.review_shot(np.zeros((11, 8, 8, 3)), Path("missing"),
                                 Path("candidate"), 11, Path("lut"), None)
        self.assertEqual(res["status"], "unmeasured")
        self.assertFalse(res["attempted"])

    def test_one_to_one_boundary_evidence(self):
        res = review.cadence_evidence([25, 50, 70], [24/30, 26/30, 52/30, 80/30], 90, [(78, 82)])
        self.assertEqual(res["observed_near_plan"], 2)
        self.assertEqual(res["unconfirmed"], [round(70/30, 3)])
        self.assertEqual(res["unplanned_detected"], [round(26/30, 3)])
        self.assertEqual(res["max_matched_offset_frames"], 2)

    def test_wrong_frame_count_and_regression_keep_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            candidate = root / "candidate"
            base.write_bytes(b"original")
            candidate.write_bytes(b"rejected")
            ref = np.full((24, 16, 16, 3), 100, dtype=np.uint8)
            src = np.full_like(ref, 130)
            with patch.object(review, "sample_encoded", return_value=src), \
                 patch.object(review.look, "fit", return_value=object()), \
                 patch.object(review.look, "write_lut"), \
                 patch.object(review, "_frame_count", return_value=23):
                res = review.review_shot(ref, base, candidate, 24, root/"grade", lambda *_: None)
                self.assertEqual(res["reason"], "Candidate frame-count mismatch")
                self.assertTrue(res["attempted"])
                self.assertFalse(res["accepted"])
            with patch.object(review, "sample_encoded", return_value=src), \
                 patch.object(review.look, "fit", return_value=object()), \
                 patch.object(review.look, "write_lut"), \
                 patch.object(review, "_frame_count", return_value=24):
                res = review.review_shot(ref, base, candidate, 24, root/"grade", lambda *_: None)
                self.assertIn("did not improve", res["reason"])
                self.assertFalse(res["accepted"])
                res = review.review_shot(ref, base, candidate, 24, root/"grade", lambda *_: None, allow_revision=False)
                self.assertFalse(res["attempted"])
            self.assertEqual(base.read_bytes(), b"original")

    def test_clipping_guard(self):
        a = np.full((12, 16, 16, 3), 100, dtype=np.uint8)
        self.assertFalse(review._safe_change(a, np.full_like(a, 255)))

    def test_upload_toggle_and_link_audio_rejected(self):
        for value in (False, True, "true"):
            with tempfile.TemporaryDirectory() as tmp:
                body = upload_body([b"ref", b"source"], auto_review=value)
                if type(value) is bool:
                    self.assertIs(read_job(io.BytesIO(body), len(body), Path(tmp))[0]["auto_review"], value)
                else:
                    with self.assertRaises(EditError):
                        read_job(io.BytesIO(body), len(body), Path(tmp))
        with tempfile.TemporaryDirectory() as tmp:
            body = upload_body([b"source"], reference_url="https://www.tiktok.com/t/Za1b2C3/", soundtrack="reference")
            with self.assertRaisesRegex(EditError, "file you supply"):
                read_job(io.BytesIO(body), len(body), Path(tmp))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class EncodedReviewIntegration(unittest.TestCase):
    def test_real_http_review_candidate_improves_silent_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # A textured source moving gently and a distinct, darker reference.
            y, x = np.mgrid[0:128, 0:72]
            values = []
            for i in range(48):
                ramp = 85 + 145 * ((x + i/3) / 90) + 10 * np.sin(y/8)
                values.append(np.clip(np.stack([ramp+5, ramp, ramp-7], axis=-1), 0, 255))
            source = np.asarray(values, dtype=np.uint8)
            reference = np.asarray(np.clip(source.astype(float)*.27+4,0,255),dtype=np.uint8)
            src, ref, off = [root / f"{name}.mp4" for name in ("src", "ref", "off")]
            for path, pixels in ((src, source), (ref, reference)):
                subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                "-s", "72x128", "-r", "30", "-i", "-", "-an", "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", str(path)], input=pixels.tobytes(), check=True)
            create_edit(ref, [src], off, frame_shape="footage", soundtrack="silent",
                        design_match=False, auto_review=False)
            server = EditorServer(0, root/"out")
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=120)
                conn.request("GET","/")
                html = conn.getresponse().read().decode()
                token = re.search(r'name="editor-token" content="([a-f0-9]+)"',html)[1]
                conn.request("POST","/edit",
                             body=upload_body([ref.read_bytes(), src.read_bytes()],
                                              soundtrack="silent",design_match=False,
                                              frame_shape="footage", auto_review=True),
                             headers={"X-Editor-Token":token,"Content-Type":"application/octet-stream"})
                response = conn.getresponse()
                data = json.loads(response.read())
                self.assertEqual(response.status, 200, data)
                out = root/"out"/data["video"].split("/")[-1]
                profile = data["profile"]
                self.assertEqual(profile["report_schema"], "reference-cut/report-1")
                shots = profile["style"]["shots"]
                self.assertEqual(shots[0]["output_start_frame"], 0)
                self.assertEqual(sum(s["output_frame_count"] for s in shots), 48)
                self.assertIn("source_start_frame", shots[0])
                report = profile["style"]["encoded_review"]
                self.assertEqual(report["verified_frames"], 48)
                self.assertEqual(report["verified_shape"], [72,128])
                self.assertEqual(report["corrections_accepted"], 1, data)
                self.assertEqual(_frame_count(out), _frame_count(off))
                a,b,c = [decode(path,0,48) for path in (ref,off,out)]
                self.assertLess(look.distance(a,c), look.distance(a,b)*.90)
                print("synthetic encoded distance", look.distance(a,b), "→", look.distance(a,c))
                streams = json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams",
                                     "-of","json",str(out)]))["streams"]
                self.assertEqual([s["codec_type"] for s in streams], ["video"])
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=3)
