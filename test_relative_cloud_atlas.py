import unittest,numpy as np
from relative_cloud_atlas import RelativeCloudAtlas
class CloudAtlasTest(unittest.TestCase):
    def test_chain_and_world_scope(self):
        rng=np.random.default_rng(25);p=rng.normal(size=(60,3));d=rng.integers(0,256,(60,32),dtype=np.uint8)
        def scan(k,idx,s,t,world="w"):
            return {"scan_id":k,"world_key":world,"metric":False,"points":((p[idx]-t)/s).tolist(),"point_descriptors":d[idx].tolist()}
        a=RelativeCloudAtlas("w");self.assertEqual(a.add(scan("A",slice(0,30),1,0))["state"],"anchor")
        self.assertEqual(a.add(scan("B",slice(10,50),1.5,2))["state"],"registered")
        self.assertEqual(a.add(scan("C",slice(32,60),.7,-1))["state"],"registered")
        q=a.preview();self.assertEqual(q["scans"],3);self.assertEqual(q["point_count"],60);self.assertFalse(q["metric"]);self.assertFalse(q["motion_allowed"])
        with self.assertRaises(ValueError):a.add(scan("D",slice(0,30),1,0,"other"))
    def test_no_overlap(self):
        rng=np.random.default_rng(7);a=RelativeCloudAtlas("w")
        for k in ("A","B"):
            scan={"scan_id":k,"world_key":"w","metric":False,"points":rng.normal(size=(40,3)).tolist(),"point_descriptors":rng.integers(0,256,(40,32),dtype=np.uint8).tolist()}
            r=a.add(scan)
        self.assertEqual(r["state"],"unregistered");self.assertEqual(a.preview()["scans"],1)
if __name__=="__main__":unittest.main()
