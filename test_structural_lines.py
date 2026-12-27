import unittest,cv2,numpy as np,time
from structural_lines import detect_structure
class StructureTest(unittest.TestCase):
    def test_perspective(self):
        a=np.zeros((240,320),np.float32)
        for x in (20,65,110,210,255,300):cv2.line(a,(x,208),(160,100),1.,2)
        for x in (32,292):cv2.line(a,(x,40),(x,190),1.,2)
        r=detect_structure(a);self.assertGreaterEqual(len(r['lines']),8);self.assertIsNotNone(r['vanishing']);self.assertAlmostEqual(r['vanishing']['x'],.5,delta=.1);self.assertFalse(r['vanishing']['motion_authorized'])
    def test_blank_parallel(self):
        a=np.zeros((240,320),np.float32);self.assertIsNone(detect_structure(a)['vanishing'])
        for y in (50,80,110,140,180):cv2.line(a,(20,y),(300,y),1.,2)
        self.assertIsNone(detect_structure(a)['vanishing'])
if __name__=='__main__':unittest.main()