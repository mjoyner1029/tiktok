import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tiktok_engine.personal_lut import canonical_cube, LUTError
from tiktok_engine.personal_edit import create_edit, EditError
from tiktok_engine.personal import read_job
from tiktok_engine import personal_color as color
from test_personal import upload_body
import test_personal

CUBE = "LUT_3D_SIZE 2\n" + "\n".join(["0.8 0.1 0.1"]*8) + "\n"

class LUTTests(unittest.TestCase):
    def test_canonicalize(self):
        with TemporaryDirectory() as folder:
            p=Path(folder); (p/"in").write_text('TITLE "test"\n# comment\n'+CUBE)
            self.assertEqual(canonical_cube(p/"in",p/"out.cube"),2)
            self.assertEqual((p/"out.cube").read_text().count("0.8 0.1 0.1"),8)

    def test_reject_malformed_and_nonfinite(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)
            for data in (CUBE+"0 0 0\n", CUBE.replace("0.8","nan",1),
                         CUBE.replace("2\n","66\n",1), CUBE.replace("LUT_3D_SIZE","LUT_1D_SIZE"),
                         CUBE+"DOMAIN_MIN 0 0 0\n", "LUT_3D_SIZE 2\n0 0 0\n"):
                (p/"in").write_text(data)
                with self.assertRaises(LUTError):
                    canonical_cube(p/"in",p/"out.cube")

    def test_job_scope_and_hdr_rejection(self):
        @color.job_color
        def run(root):
            source=root/"source"; ref=root/"ref"; lut=root/"camera.cube"
            lut.write_text(CUBE)
            color.remember(source,{"color_transfer":"arib-std-b67"})
            with self.assertRaises(LUTError):
                color.install_camera_lut(lut,[source],[ref],"bt2020","tv")
            normal=root/"normal"
            with self.assertRaises(LUTError):
                color.install_camera_lut(lut,[ref],[ref],"bt2020","tv")
            color.install_camera_lut(lut,[normal],[ref],"bt709","tv")
            self.assertIn("lut3d",color.normalize(normal))
            self.assertEqual(color.normalize(ref),"")
            return normal
        with TemporaryDirectory() as folder:
            normal=run(Path(folder))
            self.assertEqual(color.normalize(normal),"")

    def test_upload_lut_and_font_order(self):
        with TemporaryDirectory() as folder:
            data=upload_body([b"ref",b"footage",b"font",CUBE.encode()],has_overlay_font=True,has_camera_lut=True)
            options, files=read_job(io.BytesIO(data),len(data),Path(folder))
            self.assertTrue(options["has_camera_lut"])
            self.assertEqual(files[-1].read_text(),CUBE)
            self.assertEqual(files[-2].read_bytes(),b"font")

class RenderLUTTest(unittest.TestCase):
    setUpClass=classmethod(test_personal.PersonalRoundTrip.setUpClass.__func__)
    ff=staticmethod(test_personal.PersonalRoundTrip.ff)

    def test_mp4_pixels_change_before_grade(self):
        src=self.root/"lut-src.mp4"
        self.ff("-f","lavfi","-i","color=blue:s=180x320:r=30:d=2.5","-c:v","libx264",str(src))
        lut=self.root/"example.cube";lut.write_text(CUBE)
        out=self.root/"lut-result.mp4"
        report=create_edit(self.reference,[src],out,soundtrack="silent",color_match=False,
            design_match=False,frame_shape="footage",duration_mode="custom",duration_seconds=1.5,
            camera_lut_path=lut,camera_lut_matrix="bt709")
        self.assertEqual(report["duration"],1.5)
        self.assertEqual(report["style"]["color_pipeline"]["camera_lut"]["footage_inputs"],1)
        def rgb(path):
            return self.ff("-ss","0.4","-i",str(path),"-vf","scale=1:1","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1")
        before=rgb(src); after=rgb(out)
        self.assertGreater(before[2],before[0]+100)
        self.assertGreater(after[0],after[2]+100)
