import base64
import json
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tiktok_engine.personal import EditorServer
from tiktok_engine.personal_edit import create_edit
from tiktok_engine.personal_style import decode
from tiktok_engine.personal_vision import (
    Candidate,
    Ollama,
    PlannerError,
    _merge_picks,
    _spares,
)


class PlannerSafety(unittest.TestCase):
    def test_rejects_invented_ids_inadequate_duration_and_overlap(self):
        baseline = [(0, 0), (0, 30), (1, 0)]
        current = baseline.copy()
        candidates = [Candidate(0, 30, 30), Candidate(1, 30, 15), Candidate(1, 60, 30)]
        result = _merge_picks(
            [
                {"slot": 1, "candidate": 1, "reason": "would trample fallback"},
                {"slot": 2, "candidate": 2, "reason": "too short"},
                {"slot": 3, "candidate": 15, "reason": "invented"},
            ],
            [0, 1, 2],
            candidates,
            [30, 30, 30],
            current,
        )
        self.assertEqual(result, {})
        self.assertEqual(current, baseline)

    def test_equal_length_slots_can_be_swapped(self):
        assignments = [(0, 10), (1, 20)]
        picks = [
            {"slot": 1, "candidate": 2, "reason": "wide view first"},
            {"slot": 2, "candidate": 1, "reason": "reaction follows"},
        ]
        result = _merge_picks(
            picks,
            [0, 1],
            [Candidate(0, 10, 20), Candidate(1, 20, 20)],
            [20, 20],
            assignments,
        )
        self.assertEqual(assignments, [(1, 20), (0, 10)])
        self.assertEqual(result, {0: "wide view first", 1: "reaction follows"})

    def test_duplicate_slot_and_boolean_id_do_not_take_effect(self):
        assignments = [(0, 0), (1, 0), (2, 0)]
        picks = [
            {"slot": 1, "candidate": 1, "reason": "one"},
            {"slot": 1, "candidate": 2, "reason": "other"},
            {"slot": 2, "candidate": True, "reason": "not an ID"},
            {"slot": 3, "candidate": 3, "reason": "keep the detail"},
        ]
        pool = [Candidate(0, 100, 25), Candidate(1, 100, 25), Candidate(2, 100, 25)]
        result = _merge_picks(picks, [0, 1, 2], pool, [20, 20, 20], assignments)
        self.assertEqual(result, {2: "keep the detail"})
        self.assertEqual(assignments, [(0, 0), (1, 0), (2, 100)])

    def test_spare_candidates_respect_original_windows(self):
        spare = _spares([30, 20], [(0, 20), (0, 84)], [180])
        self.assertTrue(spare)
        for c in spare:
            self.assertLessEqual(c.start + c.capacity, 180)
            for a, b in [(20, 50), (84, 104)]:
                self.assertTrue(c.start >= b or c.start + c.capacity <= a)

    def test_cloud_alias_cannot_be_selected(self):
        with self.assertRaises(PlannerError):
            Ollama("gemma3:cloud")
        client = Ollama()
        with patch.object(
            client,
            "_request",
            side_effect=[
                {"models": [{"name": client.model, "size": 3500000000}]},
                {"remote_host": "https://example.org", "capabilities": ["vision"]},
            ],
        ) as request, self.assertRaisesRegex(PlannerError, "local vision"):
            client.preflight()
        self.assertEqual(
            [c.args[1] for c in request.call_args_list], ["/api/tags", "/api/show"]
        )


class FakeOllama(BaseHTTPRequestHandler):
    requests: list

    def log_message(self, *_args):
        pass

    def send_json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.requests.append((self.path, None))
        self.send_json({"models": [{"name": "gemma3:4b", "size": 3300000000}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body))
        if self.path == "/api/show":
            self.send_json({"capabilities": ["completion", "vision"], "model_info": {}})
        else:
            self.send_json(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "picks": [
                                    {
                                        "slot": 1,
                                        "candidate": 2,
                                        "reason": "Select a different source for the opening.",
                                    },
                                    {
                                        "slot": 2,
                                        "candidate": 1,
                                        "reason": "Follow with the other angle.",
                                    },
                                ]
                            }
                        )
                    }
                }
            )


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True)


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required"
)
class PlannerVideoIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.ref, cls.a, cls.b = [cls.root / f"{name}.mp4" for name in ("ref", "a", "b")]
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=128x72:r=30:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=yellow:s=128x72:r=30:d=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-c:v",
            "libx264",
            str(cls.ref),
        )
        for color, dest in zip(("red", "blue"), (cls.a, cls.b)):
            ffmpeg(
                "-f",
                "lavfi",
                "-i",
                f"color={color}:s=128x72:r=30:d=1.3",
                "-c:v",
                "libx264",
                str(dest),
            )

    def test_browser_job_takes_model_choices_and_renders_those_pixels(self):
        baseline_output = self.root / "baseline.mp4"
        with patch.object(
            Ollama, "preflight", side_effect=AssertionError("AI must be off")
        ):
            baseline = create_edit(
                self.ref,
                [self.a, self.b],
                baseline_output,
                soundtrack="silent",
                color_match=False,
                design_match=False,
            )
        self.assertEqual(baseline["style"]["planning"]["status"], "off")
        fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        FakeOllama.requests = []
        out = self.root / "browser-output"
        editor = EditorServer(0, out)
        t1 = threading.Thread(target=fake.serve_forever, daemon=True)
        t2 = threading.Thread(target=editor.serve_forever, daemon=True)
        t1.start()
        t2.start()
        c = HTTPConnection("127.0.0.1", editor.server_port, timeout=45)
        try:
            inputs = [m.read_bytes() for m in (self.ref, self.a, self.b)]
            manifest = json.dumps(
                {
                    "lengths": list(map(len, inputs)),
                    "reference_url": None,
                    "soundtrack": "silent",
                    "framing": "fill",
                    "sensitivity": 0.30,
                    "color_match": False,
                    "design_match": False,
                    "ai_planning": True,
                    "story_note": "Use a different angle in the second beat.",
                }
            ).encode()
            with patch("tiktok_engine.personal_vision.PORT", fake.server_port):
                c.request(
                    "POST",
                    "/edit",
                    struct.pack("!I", len(manifest)) + manifest + b"".join(inputs),
                    {
                        "X-Editor-Token": editor.token,
                        "Content-Type": "application/octet-stream",
                    },
                )
                res = c.getresponse()
                payload = json.loads(res.read())
            self.assertEqual(res.status, 200, payload)
            result = payload["profile"]
        finally:
            c.close()
            for server, worker in ((editor, t2), (fake, t1)):
                server.shutdown()
                server.server_close()
                worker.join(timeout=3)
        self.assertEqual(result["style"]["planning"]["selected_shots"], 2)
        self.assertEqual(result["style"]["planning"]["status"], "ai")
        self.assertEqual(
            [s["source"] for s in result["style"]["shots"]],
            [s["source"] for s in baseline["style"]["shots"]][::-1],
        )
        selected = out / payload["video"].split("/")[-1]
        new_frames = decode(selected, 0, 61)
        old_frames = decode(baseline_output, 0, 61)
        self.assertEqual(len(new_frames), 60)
        self.assertEqual(len(old_frames), len(new_frames))
        self.assertGreater(float(cv2.absdiff(new_frames[5], old_frames[5]).mean()), 90)
        self.assertEqual(
            [path for path, _ in FakeOllama.requests],
            ["/api/tags", "/api/show", "/api/chat"],
        )
        chat = FakeOllama.requests[-1][1]
        self.assertNotIn("tools", chat)
        self.assertIn("different angle", chat["messages"][1]["content"])
        images = chat["messages"][1]["images"]
        self.assertEqual(len(images), 2)
        for encoded in images:
            self.assertIsNotNone(
                cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), 1)
            )

    def test_model_failure_falls_back_and_records_why(self):
        with patch.object(
            Ollama, "preflight", side_effect=PlannerError("Test offline")
        ):
            p = create_edit(
                self.ref,
                [self.a, self.b],
                self.root / "offline.mp4",
                soundtrack="silent",
                ai_planning=True,
                color_match=False,
            )
        self.assertEqual(p["style"]["planning"]["status"], "fallback")
        self.assertEqual(p["style"]["planning"]["note"], "Test offline")
        self.assertTrue(all(s["selection"] == "rules" for s in p["style"]["shots"]))
