import unittest,numpy as np
from merge_3d import merge
class MergeTest(unittest.TestCase):
    def test_known(self):
        rng=np.random.default_rng(9);a=rng.normal(size=(40,3));d=rng.integers(0,256,(40,32),dtype=np.uint8)
        first={"points":a.tolist(),"point_descriptors":d.tolist()}
        second={"points":((a-2)/1.5).tolist(),"point_descriptors":d.tolist()}
        m=merge(first,second);self.assertEqual(m["shared_correspondences"],40);self.assertAlmostEqual(m["registration"]["scale"],1.5,places=5);self.assertFalse(m["metric"])
if __name__=="__main__":unittest.main()
