import unittest
import numpy as np
from spatial_engine import Scene
from depth_atlas import demo_views,visible_mesh,View
from stereo_depth import StereoDepth,Calibration
class EngineTest(unittest.TestCase):
    def test_ray_hit_both_planes(self):
        c,v=demo_views(4);m=visible_mesh(c,v);s=Scene(m["vertices"],m["faces"])
        for x,z in ((-.2,1.7),(.2,3.)):
            r=s.raycast([0,0,0],[x,0,1])
            self.assertEqual(r["state"],"HIT");self.assertAlmostEqual(r["point"][2],z,delta=.02)
        self.assertEqual(s.raycast([0,0,0],[0,0,-1])["state"],"UNKNOWN")
    def test_stereo_to_mesh(self):
        c=Calibration(300.,300.,159.5,119.5,.064,320,240,True);s=StereoDepth(c)
        texture=np.random.default_rng(77).integers(0,256,(240,320),dtype=np.uint8)
        views=[]
        for i,offset in enumerate((0,12,-12)):
            left=np.roll(texture,-offset,axis=1);right=np.roll(texture,-offset-12,axis=1)
            result=s.compute(left,right,i,i);self.assertEqual(result.state,"VALID")
            views.append(View(result.depth_m,np.eye(3),np.array([offset/12*.064,0.,0.]),float(i),"fixture",True))
        m=visible_mesh(c,views);self.assertGreater(len(m["faces"]),1000)
        self.assertAlmostEqual(float(np.median(m["vertices"][:,2])),1.6,delta=.03)
        engine=Scene(m["vertices"],m["faces"])
        hit=engine.raycast([0,0,0],[0,0,1]);self.assertEqual(hit["state"],"HIT")
        self.assertAlmostEqual(hit["distance_m"],1.6,delta=.03)
    def test_invalid_mesh_and_unknown(self):
        with self.assertRaises(ValueError):Scene(np.zeros((3,3)),np.array([[0,1,3]]))
        r=Scene(np.zeros((0,3)),np.zeros((0,3),dtype=int)).raycast([0,0,0],[0,0,1])
        self.assertEqual(r["state"],"UNKNOWN")
if __name__=="__main__":unittest.main()

