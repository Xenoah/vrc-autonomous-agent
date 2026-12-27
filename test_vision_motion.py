import unittest,numpy as np,cv2
from vision_motion import flow,metric_points
class MotionTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(4);a=rng.random((240,320),dtype=np.float32);self.img=cv2.GaussianBlur(a,(3,3),0)
    def test_direction(self):
        b=cv2.warpAffine(self.img,np.float32([[1,0,24],[0,1,0]]),(320,240))
        self.assertEqual(flow(self.img,b)["direction"],"look_left")
    def test_still(self):self.assertEqual(flow(self.img,self.img)["direction"],"stationary")
    def test_blank(self):self.assertEqual(flow(np.zeros((240,320)),np.zeros((240,320)))["direction"],"unknown")
    def test_metric(self):
        rng=np.random.default_rng(3);xyz=rng.uniform([-2,-1,3],[2,1,8],(100,3))
        K=np.array([[220.,0,160],[0,220.,120],[0,0,1.]])
        def project(x):
            q=x@K.T
            return (q[:,:2]/q[:,2:]).astype(np.float32)
        a=project(xyz);b=project(xyz+np.array([.35,0,0]))
        p,angle=metric_points(a,b,K,.35)
        self.assertGreater(len(p),70);self.assertGreater(angle,1)
        self.assertLess(abs(np.median(p[:,2])-np.median(xyz[:,2])),.3)
    def test_no_scale(self):
        a=np.zeros((30,2),np.float32)
        with self.assertRaises(ValueError):metric_points(a,a,np.eye(3),0)
if __name__=="__main__":unittest.main()
