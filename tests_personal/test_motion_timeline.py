import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tiktok_engine import personal_motion_fx as fx
from tiktok_engine import personal_style as style
from tiktok_engine.personal_edit import create_edit, _frame_count


def texture():
    rng = np.random.default_rng(42)
    return rng.integers(20, 230, (style.H,style.W,3), dtype=np.uint8)


def warp(image, zoom, shift):
    h,w = image.shape[:2]
    m=cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),0,zoom)
    m[0,2]+=shift
    return cv2.warpAffine(image,m,(w,h),borderMode=cv2.BORDER_REPLICATE)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
class MotionPipelineTests(unittest.TestCase):
    def test_camera_keys_move_encoded_user_pixels_at_measured_points(self):
        original = texture()
        frames = np.stack([warp(original, 1+.15*np.sin(i/35*np.pi), 5*np.sin(i/35*np.pi)) for i in range(36)])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ref,src,out=[root/f"{k}.mp4" for k in ("reference","source","result")]
            for p,data in ((ref,frames),(src,np.stack([original]*36))):
                subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24",
                  "-s",f"{style.W}x{style.H}","-r","30","-i","-","-c:v","libx264","-pix_fmt",
                  "yuv420p",str(p)],input=data.tobytes(),check=True)
            p=create_edit(ref,[src],out,soundtrack="silent",color_match=False,design_match=False)
            self.assertEqual(p["cuts"],0)
            keys=p["style"]["shots"][0]["camera_keyframes"]
            self.assertGreaterEqual(len(keys),4)
            self.assertGreater(max(k["zoom"] for k in keys)-keys[0]["zoom"],.04)
            self.assertEqual(_frame_count(out),36)
            encoded=style.decode(out,0,36)
            self.assertGreater(float(cv2.absdiff(encoded[0],encoded[16]).mean()),8)


    def test_cross_zoom_detection_reaches_the_exported_timeline(self):
        a = texture()
        b = np.roll(a, 31, axis=1)
        before = cv2.GaussianBlur(warp(a, 1.09, 0), (5,5), 0)
        after = cv2.GaussianBlur(warp(b, 1.09, 0), (5,5), 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, first, second, out = [root/f"{k}.mp4" for k in ("ref","first","second","out")]
            for file, frames in (
                (ref, np.stack([a]*23+[before,after]+[b]*23)),
                (first, np.stack([np.roll(a,i//3,axis=1) for i in range(30)])),
                (second, np.stack([np.roll(b,i//3,axis=0) for i in range(30)])),
            ):
                subprocess.run(
                    ["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",
                     f"{style.W}x{style.H}","-r","30","-i","-","-c:v","libx264","-pix_fmt",
                     "yuv420p",str(file)],input=frames.tobytes(),check=True,
                )
            # Seed the candidate cut. The real decoded frames still have to
            # demonstrate two opposite radial motions and receive the effect.
            with patch("tiktok_engine.personal_edit._detect_cuts", return_value=[.8]):
                result = create_edit(ref,[first,second],out,soundtrack="silent",
                                     design_match=False,color_match=False)
            matches=[event for event in result["style"]["transitions"] if event["type"]=="cross_zoom"]
            self.assertEqual(len(matches),1)
            self.assertEqual(matches[0]["rendered"],"approximated")
            self.assertTrue(matches[0]["moving_inputs"])
            self.assertEqual(_frame_count(out),48)
            data=style.decode(out,0,48)
            midpoint=data[round(matches[0]["time"]*30)]
            self.assertTrue(55<float(midpoint.mean())<210)

    def test_speed_keyframes_change_playback_in_encoded_frames(self):
        t = np.linspace(0,1,7)
        reference = (t,np.c_[np.zeros(7),.18*t**2,np.zeros(7)])
        source = (t,np.c_[np.zeros(7),.16*t,np.zeros(7)])
        keys = fx.time_remap(reference,source,36)
        self.assertTrue(keys)
        frames = np.repeat(np.arange(25,205,5,dtype=np.uint8),32*32).tobytes()
        cmd = ["ffmpeg","-v","error","-f","rawvideo","-pixel_format","gray",
               "-video_size","32x32","-framerate","30","-i","-","-vf",
               fx.time_filter(keys,30),"-frames:v","36","-pix_fmt","gray",
               "-f","rawvideo","-"]
        result = np.frombuffer(subprocess.check_output(cmd,input=frames),np.uint8).reshape(-1,32,32)
        self.assertEqual(len(result),36)
        self.assertLess(float(result[18].mean()), 25+18*5-5)


class MotionEffectTests(unittest.TestCase):
    def test_cross_zoom_transforms_moving_sources_instead_of_flashing(self):
        a,b=texture(),np.roll(texture(),30,axis=1)
        for kind in ("cross_zoom","whip_blur"):
            with self.subTest(kind=kind):
                self.assertTrue(np.array_equal(fx.transform_transition(a,b,0,kind,.15),a))
                self.assertTrue(np.array_equal(fx.transform_transition(a,b,1,kind,.15),b))
                midpoint=fx.transform_transition(a,b,.5,kind,.18)
                same_mix=(a.astype(np.int16)+b.astype(np.int16))*.5
                self.assertGreater(float(np.abs(midpoint-same_mix).mean()),9)
                self.assertTrue(35 < midpoint.mean() < 220)

    def test_detector_recognizes_radial_approach_and_release(self):
        a=texture()
        b=np.roll(a,31,axis=1)
        z1=cv2.GaussianBlur(warp(a,1.09,0),(5,5),0)
        z2=cv2.GaussianBlur(warp(b,1.09,0),(5,5),0)
        ref=np.stack([a]*23+[z1,z2]+[b]*23)
        self.assertEqual([e.kind for e in style.analyze_boundaries(ref,[24])],["cross_zoom"])

    def test_transition_uses_actual_motion_from_both_sides(self):
        a=texture()
        left=[np.roll(a,n,axis=1) for n in [0,3,6,9]]
        right=[np.roll(a,n,axis=0) for n in [0,4,8,12]]
        changing=list(style._effects(left+right,4,style.Transition(4,"cross_zoom",4,4,.12)))
        frozen=list(style._effects([left[-1]]*4+[right[0]]*4,4,style.Transition(4,"cross_zoom",4,4,.12)))
        self.assertEqual(len(changing),8)
        self.assertGreater(np.abs(changing[3].astype(float)-frozen[3]).mean(),2)
        self.assertGreater(np.abs(changing[4].astype(float)-frozen[4]).mean(),2)

    def test_motion_speed_map_has_internal_ramp_but_keeps_boundaries(self):
        t=np.linspace(0,1,7)
        reference=(t,np.c_[np.zeros(7), .18*t**2, np.zeros(7)])
        source=(t,np.c_[np.zeros(7), .16*t, np.zeros(7)])
        keys=fx.time_remap(reference,source,36)
        self.assertGreater(len(keys),2)
        self.assertEqual((keys[0].output_frame,keys[-1].output_frame),(0,35))
        self.assertTrue(all(a.output_frame < b.output_frame for a,b in zip(keys,keys[1:])))
        self.assertGreater(max(k.output_frame-k.frame for k in keys),1.4)
        self.assertIn("setpts=",fx.time_filter(keys,30))
        self.assertEqual(fx.time_remap(source,source,36),[])
