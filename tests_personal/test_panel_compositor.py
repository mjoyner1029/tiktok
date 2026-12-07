import unittest
import numpy as np
from tiktok_engine.personal_panels import right_panels


class PanelTests(unittest.TestCase):
    def test_multiple_independent_regions_and_no_full_frame_overlay(self):
        base=np.full((120,80,3),30,np.uint8)
        panels=[np.full_like(base,c) for c in (100,150,220)]
        final=right_panels(base,panels,1)
        self.assertEqual(final.shape,base.shape)
        self.assertTrue(np.array_equal(final[:,:50],base[:,:50]))
        self.assertEqual([int(final[k,-1,0]) for k in (20,60,100)],[100,150,220])
        panels[1][:]=177
        moving=right_panels(base,panels,1)
        self.assertEqual(int(moving[60,-1,0]),177)
        self.assertTrue(np.array_equal(final[:40],moving[:40]))

    def test_panel_entrances_are_staggered(self):
        base=np.full((120,80,3),30,np.uint8)
        end=right_panels(base,[np.full_like(base,220)]*3,.14,stagger=.13)
        self.assertGreater(int(end[20,-1,0]),40)
        self.assertEqual(int(end[100,-1,0]),30)
