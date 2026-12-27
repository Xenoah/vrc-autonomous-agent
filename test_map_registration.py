import unittest,numpy as np
from map_registration import register
class RegTest(unittest.TestCase):
    def test_robust(self):
        rng=np.random.default_rng(4);a=rng.normal(size=(50,3));ang=.4
        R=np.array([[np.cos(ang),0,np.sin(ang)],[0,1,0],[-np.sin(ang),0,np.cos(ang)]])
        b=1.5*a@R.T+np.array([1.,2.,-.5]);b[:10]=rng.normal(size=(10,3))*8
        r=register(a,b);self.assertEqual(r["inliers"],40);self.assertAlmostEqual(r["scale"],1.5,places=5);self.assertFalse(r["metric"])
    def test_reject(self):
        with self.assertRaises(ValueError):register(np.zeros((20,3)),np.zeros((20,3)))
if __name__=="__main__":unittest.main()
