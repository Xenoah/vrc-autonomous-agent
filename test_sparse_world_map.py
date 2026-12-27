import unittest,numpy as np,cv2
from sparse_world_map import SparseMap
from master_follow import FollowSample,decide_follow
class SparseTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(2);self.a=cv2.GaussianBlur(rng.random((240,320),dtype=np.float32),(3,3),0)
    def test_relocalize(self):
        m=SparseMap("test");m.add("A",self.a)
        self.assertEqual(m.locate(self.a)["name"],"A");self.assertFalse(m.locate(self.a)["motion_allowed"]);self.assertIsNone(m.locate(self.a)["position"]);self.assertLess(m.memory_bytes(),7000)
    def test_metric_guard(self):
        with self.assertRaises(ValueError):SparseMap("test").add("A",self.a,position=(1,2,3))
    def test_alias_ambiguity(self):
        m=SparseMap("test");m.add("A",self.a);m.add("B",self.a,from_name="A")
        self.assertEqual(m.locate(self.a)["state"],"unknown")
    def test_follow(self):
        a=FollowSample(.1,True,(0,0,0),(2.5,0,0),True,True,True,True,True)
        self.assertEqual(decide_follow(a)[0],"PLAN")
        self.assertEqual(decide_follow(FollowSample(.1,False,(0,0,0),(2.5,0,0),True,True,True,True,True))[0],"STOP")
        self.assertEqual(decide_follow(FollowSample(.1,True,(0,0,0),(1.5,0,0),True,True,True,True,True))[0],"HOLD")
if __name__=="__main__":unittest.main()
