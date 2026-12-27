import unittest,cv2,numpy as np
from continuous_motion import step_flow,grade_sequence
from recovery import *
class TestContinuous(unittest.TestCase):
    def test_tracking(self):
        rng=np.random.default_rng(77);a=cv2.GaussianBlur(rng.random((240,320),dtype=np.float32),(3,3),0)
        frames=[a]+[cv2.warpAffine(a,np.float32([[1,0,x],[0,1,0]]),(320,240)) for x in (0,5,10,15,20,20,20,20,20,20,20)]
        ts=[i*.04 for i in range(len(frames))]
        r=grade_sequence(frames,ts,.08,.20)
        self.assertEqual(r["actual"],"look_left");self.assertTrue(r["stop"])
    def test_radial_lk(self):
        from vision_motion import radial_lk_evidence
        rng=np.random.default_rng(41);a=cv2.GaussianBlur(rng.random((240,320),dtype=np.float32),(3,3),0)
        for scale in (1.04,.96):
            b=cv2.warpAffine(a,cv2.getRotationMatrix2D((160,120),0,scale),(320,240),borderMode=cv2.BORDER_REFLECT101)
            r=radial_lk_evidence(a,b);self.assertIsNotNone(r);self.assertEqual(np.sign(r['radial_lk_px']),np.sign(scale-1))
        self.assertIsNone(radial_lk_evidence(a,a))
        b=cv2.warpAffine(a,np.float32([[1,0,9],[0,1,0]]),(320,240));self.assertIsNone(radial_lk_evidence(a,b))
        b=cv2.warpAffine(a,np.float32([[1,0,0],[0,1,9]]),(320,240));self.assertIsNone(radial_lk_evidence(a,b))
    def test_recovery(self):
        r=Recovery();self.assertFalse(r.update(1,valid=False,world_loading=True)["input_allowed"])
        self.assertEqual(r.update(2,valid=False,world_loading=True)["state"],"TRANSITION")
        self.assertTrue(r.update(3,valid=True)["input_allowed"])
        self.assertEqual(r.update(4,valid=False,falling=True)["state"],"FALL_RECOVERY")
        self.assertTrue(r.update(10,valid=False,falling=True)["query_gpt"])
        self.assertTrue(r.update(11,valid=True)["input_allowed"])
if __name__=="__main__":unittest.main()
