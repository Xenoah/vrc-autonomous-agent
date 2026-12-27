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
    def test_recovery(self):
        r=Recovery();self.assertFalse(r.update(1,valid=False,world_loading=True)["input_allowed"])
        self.assertEqual(r.update(2,valid=False,world_loading=True)["state"],"TRANSITION")
        self.assertTrue(r.update(3,valid=True)["input_allowed"])
        self.assertEqual(r.update(4,valid=False,falling=True)["state"],"FALL_RECOVERY")
        self.assertTrue(r.update(10,valid=False,falling=True)["query_gpt"])
        self.assertTrue(r.update(11,valid=True)["input_allowed"])
if __name__=="__main__":unittest.main()
