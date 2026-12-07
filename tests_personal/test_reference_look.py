import unittest

import numpy as np
import cv2

from tiktok_engine import personal_flash, personal_look, personal_type
from tiktok_engine.personal_filmcraft import oklab
from tiktok_engine.personal_style import find_flash_pulses


class LookTest(unittest.TestCase):
    def test_visible_crop_uses_only_selected_part(self):
        pixels = np.zeros((8, 36, 64, 3), np.uint8)
        pixels[:, :, :24] = (200, 70, 100)
        self.assertEqual(personal_look.visible_pixels(pixels, 16/9, 9/16, (1, .5)).max(), 0)

    def test_contrast_and_palette_fit_improves_match(self):
        ramp = np.tile(np.linspace(35, 195, 128, dtype=np.float32), (72, 1))
        source = np.stack((ramp + 10, ramp, ramp - 10), axis=-1)
        reference = np.stack((ramp * 1.12 - 2, ramp * 1.12 + 8, ramp * 1.13 + 5), axis=-1)
        reference = np.repeat(np.clip(reference, 0, 255)[None], 8, 0).astype(np.uint8)
        source = np.repeat(source[None], 8, 0).astype(np.uint8)
        look = personal_look.fit(reference, source)
        self.assertIsNotNone(look)
        self.assertTrue(np.all(np.diff(look.output) >= 0))
        actual = np.rint(255 * personal_look.transfer(oklab(source.astype(np.float32) / 255), look)).astype(np.uint8)
        self.assertLess(personal_look.distance(reference, actual), .90*personal_look.distance(reference, source))

    def test_local_cyan_flash_retains_direction_and_tint(self):
        frames = np.full((3, 72, 128, 3), 65, np.uint8)
        frames[1, :, :55] = (202, 252, 242)
        pulses = find_flash_pulses(frames)
        self.assertIn(1, pulses)
        light = personal_flash.measure(frames, 1, pulses[1])
        self.assertEqual(light.alpha.shape, (5,8))
        result = personal_flash.render(frames[0], light)
        self.assertGreater(float(result[:, :30, 1].mean()), 160)
        self.assertGreater(float(result[:, :30, 1].mean()), float(result[:, :30, 0].mean()) + 20)
        self.assertEqual(int(result[:, -20:].max()), 65)

    def test_font_choice_is_a_silhouette_comparison(self):
        choice, score = personal_type.fit_mask(personal_type.mask_for(personal_type.load("dela"), "REC"))
        self.assertEqual(choice, "dela")
        self.assertGreater(score, .88)
        self.assertIsNone(personal_type.fit_mask(np.full((12,40),255,np.uint8))[0])
