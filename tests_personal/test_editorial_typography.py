"""Visual and entry-point checks for the optional editorial title."""
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import unittest
from PIL import Image
import numpy as np

from tiktok_engine.personal_edit import EditError, create_edit
from tiktok_engine.personal_editorial import render_title
from tiktok_engine.personal import read_job
from test_personal import upload_body
import test_personal


class EditorialTypographyTest(unittest.TestCase):
    def test_fits_both_orientations_and_preserves_blank(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "title.png"
            for w, h in [(1080, 1920), (1920, 1080), (90, 160)]:
                render_title(path, "An editorial title", "A quiet second line", w, h)
                img = np.asarray(Image.open(path))
                self.assertEqual(img.shape, (h, w, 4))
                for center in [.30, .69]:
                    y, x = np.where(img[int((center-.15)*h):int((center+.15)*h), :, 3] > 0)
                    self.assertGreater(len(x), 0)
                    self.assertGreaterEqual(x.min(), int(.05*w))
                    self.assertLess(x.max(), int(.95*w))
                render_title(path, "", "", w, h)
                self.assertFalse(np.any(np.asarray(Image.open(path))[:, :, 3]))

    def test_manifest_rejects_invalid_mode_and_text(self):
        with TemporaryDirectory() as directory:
            for kw in [{"overlay_mode": "fake"}, {"editorial_subtitle": "x"*49}]:
                data = upload_body([b"a", b"b"], **kw)
                with self.assertRaises(EditError):
                    read_job(io.BytesIO(data), len(data), Path(directory))


class EditorialRenderTest(unittest.TestCase):
    setUpClass = classmethod(test_personal.PersonalRoundTrip.setUpClass.__func__)
    ff = staticmethod(test_personal.PersonalRoundTrip.ff)

    def test_edit_title_timed_and_hud_persistent(self):
        # Four seconds of original synthetic footage, silent; no reference soundtrack.
        source = self.root / "editorial-source.mp4"
        self.ff("-f", "lavfi", "-i", "color=black:s=180x320:r=30:d=4.5",
                "-c:v", "libx264", str(source))
        result = self.root / "editorial-output.mp4"
        report = create_edit(
            self.reference, [source], result, soundtrack="silent",
            color_match=False, frame_shape="footage", duration_mode="custom",
            duration_seconds=4.0, recording_overlay=True, overlay_mode="editorial",
            viewfinder_label="A NEW STORY", editorial_subtitle="original words",
        )
        self.assertEqual(report["duration"], 4.0)
        self.assertEqual((report["width"], report["height"]), (180, 320))
        self.assertTrue(report["style"]["viewfinder"]["recording_marks"])
        self.assertTrue(report["style"]["editorial_title"]["rendered"])
        self.assertEqual(report["style"]["editorial_title"]["duration"], 3.0)
        # Opening title is colored and present; after 3s it disappears.
        def frame(time):
            return np.frombuffer(self.ff("-ss", str(time), "-i", str(result),
                "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"),
                dtype=np.uint8).reshape(320, 180, 3)
        early = frame(.5)
        late = frame(3.5)
        def amber_count(arr):
            patch = arr[55:245].astype(int)
            return np.count_nonzero((patch[:,:,0] > 120) & (patch[:,:,1] > 90)
                                    & (patch[:,:,0]-patch[:,:,2] > 80))
        self.assertGreater(amber_count(early), 20)
        self.assertLess(amber_count(late), 10)
        # Recording marks remain visible in the top region.
        self.assertGreater(np.count_nonzero(late[:65, :, 0] > 160), 2)
