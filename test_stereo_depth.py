import unittest,time
import numpy as np
import cv2
from stereo_depth import Calibration,StereoDepth
class StereoTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.c=Calibration(300,300,159.5,119.5,.064,320,240,True)
        self.s=StereoDepth(self.c,64)
        rng=np.random.default_rng(76)
        self.left=rng.integers(0,256,(240,320),dtype=np.uint8)
    def pair(self,shift):
        return np.roll(self.left,-shift,axis=1)
    def test_plane_known_depth(self):
        for shift in (6,12,24):
            r=self.s.compute(self.left,self.pair(shift),0,0)
            self.assertEqual(r.state,'VALID')
            self.assertGreater(r.valid_fraction,.50)
            self.assertAlmostEqual(float(np.nanmedian(r.depth_m)),300*.064/shift,delta=.025)
            self.assertGreater(len(self.s.point_cloud(r)),100)
    def test_blank_and_duplicate_eyes(self):
        blank=np.full_like(self.left,255)
        for l,r in ((blank,blank),(self.left,self.left),(self.left,blank)):
            d=self.s.compute(l,r,0,0)
            self.assertEqual(d.state,'UNKNOWN')
            self.assertFalse(np.isfinite(d.depth_m).any())
            self.assertEqual(len(self.s.point_cloud(d)),0)
    def test_wrong_direction_not_depth(self):
        self.assertEqual(self.s.compute(self.left,self.pair(-12),0,0).state,'UNKNOWN')
    def test_async_and_shape(self):
        self.assertEqual(self.s.compute(self.left,self.pair(10),0,.03).state,'UNKNOWN')
        self.assertEqual(self.s.compute(self.left[:100],self.pair(10),0,0).state,'UNKNOWN')
    def test_bad_calibration(self):
        with self.assertRaises(ValueError):StereoDepth(Calibration(300,300,159,119,.064,320,240,False))
        with self.assertRaises(ValueError):StereoDepth(Calibration(300,300,159,119,0,320,240,True))
    def test_textureless_area_rejected(self):
        l=self.left.copy();l[:,100:180]=255;r=np.roll(l,-12,axis=1)
        result=self.s.compute(l,r,0,0)
        self.assertEqual(result.state,'VALID')
        self.assertFalse(np.isfinite(result.depth_m[20:220,110:170]).any())
if __name__=='__main__':unittest.main()
