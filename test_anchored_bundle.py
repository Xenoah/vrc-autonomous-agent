import unittest,numpy as np
from anchored_bundle import merge_shared,project
class BundleTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(55);self.p=rng.uniform([-2,-1,5],[2,1,15],(100,3));self.K=np.array([[320,0,320],[0,320,240],[0,0,1.]])
        self.R=np.eye(3);self.t1=np.array([1.,0,0]);self.t2=np.array([0.,0,1.]);self.scale=.65
    def scan(self,p,t):
        u0,_=project(self.K@np.c_[self.R,np.zeros(3)],p);u1,_=project(self.K@np.c_[self.R,t],p)
        return {"points":p.tolist(),"anchor_ids":list(range(len(p))),"uv_anchor":u0.tolist(),"uv_view":u1.tolist(),"pose":{"rotation_matrix":self.R.tolist(),"translation_unit":t.tolist()}}
    def test_shared_anchor(self):
        a=self.scan(self.p,self.t1);b=self.scan(self.p/self.scale,self.t2)
        r=merge_shared(a,b,self.K);self.assertGreaterEqual(r["point_count"],95);self.assertAlmostEqual(r["relative_scale"],self.scale,places=2);self.assertFalse(r["metric"])
    def test_reject_bad_anchor_or_view(self):
        a=self.scan(self.p,self.t1);b=self.scan(self.p/self.scale,self.t2)
        b["uv_anchor"][0][0]+=4
        with self.assertRaises(ValueError):merge_shared(a,b,self.K)
        b=self.scan(self.p/self.scale,self.t2);b["uv_view"]=(np.asarray(b["uv_view"])+30).tolist()
        with self.assertRaises(ValueError):merge_shared(a,b,self.K)
if __name__=="__main__":unittest.main()
