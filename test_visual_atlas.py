import unittest,numpy as np,cv2
from sparse_world_map import SparseMap
from visual_atlas import WorldAtlas,quality,Landmark
class AtlasTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(12);self.im=cv2.GaussianBlur(rng.random((240,320),dtype=np.float32),(3,3),0)
        self.im2=cv2.GaussianBlur(rng.random((240,320),dtype=np.float32),(3,3),0)
    def test_world_and_alias(self):
        a=WorldAtlas("test");m=SparseMap("test");m.add("A",self.im);m.add("B",self.im,from_name="A");a.add_map("1",m)
        self.assertEqual(a.build_aliases(),1)
        n=a.nodes["1:A"];r=a.locate(n.p,n.d);self.assertEqual(r["state"],"candidate");self.assertFalse(r["motion_allowed"])
        self.assertEqual(a.route("1:A","1:B"),["1:A","1:B"]);self.assertEqual(a.route("1:B","1:A"),[])
        with self.assertRaises(ValueError):a.add_map("2",SparseMap("different"))
    def test_temporal_and_unknown(self):
        a=WorldAtlas("test");m=SparseMap("test");m.add("A",self.im);a.add_map("1",m);a.build_aliases()
        p,d=m.features(self.im2);self.assertEqual(a.locate(p,d)["state"],"unknown")
        n=a.nodes["1:A"];r=a.locate(n.p,n.d)
        self.assertEqual(a.confirm(r,1,1),"VERIFYING")
        self.assertEqual(a.confirm(r,1.2,1),"VERIFYING")
        self.assertEqual(a.confirm(r,1.4,1),"RELOCALIZED_HINT")
        self.assertEqual(a.confirm(r,1.6,2),"VERIFYING")
        self.assertEqual(a.confirm({"state":"ambiguous"},1.8,2),"LOST")
    def test_ambiguous_no_alias(self):
        a=WorldAtlas("test");m=SparseMap("test");m.add("A",self.im);m.add("B",self.im,from_name="A");a.add_map("1",m)
        n=a.nodes["1:A"];self.assertEqual(a.locate(n.p,n.d)["state"],"ambiguous")
    def test_region_hint_no_motion(self):
        a=WorldAtlas("test");m=SparseMap("test");m.add("A",self.im);m.add("B",self.im,from_name="A");a.add_map("1",m)
        # Deliberately keep separate landmark identities in the one observed region.
        a.build_aliases();a.alias={"1:A":"1:A","1:B":"1:B"}
        n=a.nodes["1:A"];r=a.locate(n.p,n.d);self.assertEqual(r["state"],"region_candidate");self.assertFalse(r["motion_allowed"])
        a.confirm(r,1,1);a.confirm(r,1.3,1);self.assertEqual(a.confirm(r,1.6,1),"REGION_HINT")
    def test_no_spatial_coverage(self):
        rng=np.random.default_rng(4);d=rng.integers(0,256,(40,32),dtype=np.uint8);p=rng.random((40,2),dtype=np.float32)*.05
        self.assertIsNone(quality(Landmark("a",p,d),Landmark("b",p,d)))
if __name__=="__main__":unittest.main()
