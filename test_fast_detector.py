import unittest,numpy as np
from fast_detector import prep,decode
class FastTest(unittest.TestCase):
    def test_decode(self):
        pred=np.zeros((1,3549,85),dtype=np.float32)
        i=20*52+20;pred[0,i,:]=0;pred[0,i,2:4]=np.log([10,15]);pred[0,i,4]=.9;pred[0,i,5]=.9
        d=decode(pred,1.,416,416,False)
        self.assertEqual(len(d),1);self.assertEqual(d[0]["kind"],"avatar");self.assertAlmostEqual(d[0]["detector_score"],.81,places=2)
        self.assertIsNone(d[0]["confidence"])
    def test_letterbox(self):
        a=np.ones((200,400,3),dtype=np.uint8)*100;b,r=prep(a,False)
        self.assertEqual(b.shape,(1,3,416,416));self.assertAlmostEqual(r,1.04);self.assertTrue((b[0,:,300,300]==114).all())
if __name__=="__main__":unittest.main()
