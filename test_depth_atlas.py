import unittest,dataclasses
import numpy as np
from depth_atlas import View,visible_mesh,MarkerAtlas,demo_views,preview_payload
class MeshTests(unittest.TestCase):
    def setUp(self):self.c,self.views=demo_views()
    def test_two_surfaces(self):
        m=visible_mesh(self.c,self.views)
        self.assertGreater(m["coverage"],.85);self.assertGreater(len(m["faces"]),1000)
        z=m["vertices"][:,2];self.assertTrue(np.all((abs(z-1.7)<.02)|(abs(z-3)<.02)))
        self.assertLess(np.ptp(z[m["faces"]],axis=1).max(),.03)
    def test_quad_optimization(self):
        m=visible_mesh(self.c,self.views)
        self.assertEqual(m["quads"].shape[1],4)
        self.assertLess(len(m["quads"]),len(m["faces"])//2)
        self.assertEqual(int(np.sum(m["quad_spans"]**2)),len(m["faces"])//2)
        z=m["vertices"][:,2]
        self.assertLess(np.ptp(z[m["quads"]],axis=1).max(),.03)
    def test_no_bridge_hole(self):
        c,v=self.c,self.views;d=v[0].depth.copy();d[95:101,40:120]=np.nan
        m=visible_mesh(c,[dataclasses.replace(v[0],depth=d),*v[1:]])
        self.assertFalse(m["confirmed"][98,80])
        # No vertex along the hole; triangles require all cell pixels.
        p=m["vertices"];uv=np.column_stack((c.fx*p[:,0]/p[:,2]+c.cx,c.fy*p[:,1]/p[:,2]+c.cy))
        self.assertFalse(((uv[:,0]>40)&(uv[:,0]<120)&(uv[:,1]>95)&(uv[:,1]<101)).any())
    def test_blank_unknown(self):
        v=dataclasses.replace(self.views[0],depth=np.full_like(self.views[0].depth,np.nan))
        m=visible_mesh(self.c,[v,*self.views[1:]])
        self.assertEqual(m["state"],"UNKNOWN");self.assertEqual(len(m["faces"]),0)
    def test_rotation_only_not_confirmation(self):
        v=dataclasses.replace(self.views[1],translation=np.zeros(3))
        self.assertEqual(visible_mesh(self.c,[self.views[0],v])["state"],"UNKNOWN")
    def test_free_space_contradiction(self):
        v=dataclasses.replace(self.views[1],depth=np.full_like(self.views[1].depth,5.))
        m=visible_mesh(self.c,[self.views[0],v,self.views[2]])
        self.assertFalse(m["confirmed"][100,100])
    def test_occlusion_does_not_confirm(self):
        v=dataclasses.replace(self.views[1],depth=np.full_like(self.views[1].depth,.5))
        self.assertEqual(visible_mesh(self.c,[self.views[0],v])["state"],"UNKNOWN")
    def test_epoch_and_pose(self):
        for v in (dataclasses.replace(self.views[1],epoch="other"),
                  dataclasses.replace(self.views[1],stamp=self.views[0].stamp),
                  dataclasses.replace(self.views[1],pose_verified=False),
                  dataclasses.replace(self.views[1],rotation=np.zeros((3,3)))):
            with self.assertRaises(ValueError):visible_mesh(self.c,[self.views[0],v])
    def test_marker_reobservations(self):
        a=MarkerAtlas("synthetic")
        m=visible_mesh(self.c,self.views);ids={x["id"] for x in a.update(m,"synthetic")}
        for i in range(1,10):
            c,v=demo_views(i);m=visible_mesh(c,v)
            seen={x["id"] for x in a.update(m,"synthetic")}
            self.assertGreater(len(seen&ids)/len(ids),.8)
        restored=MarkerAtlas.restore(a.checkpoint(),"synthetic")
        self.assertEqual(restored.checkpoint(),a.checkpoint())
        self.assertEqual({x["id"] for x in restored.update(m,"synthetic")},{x["id"] for x in a.update(m,"synthetic")})
        with self.assertRaises(ValueError):MarkerAtlas.restore(a.checkpoint(),"other")
        with self.assertRaises(ValueError):a.update(m,"other")
        self.assertEqual(a.update({"vertices":np.empty((0,3))},"synthetic"),[])
    def test_payload(self):
        m=visible_mesh(self.c,self.views)
        p=preview_payload(m,[],"synthetic");self.assertEqual(p["depth_unknown"],-1)
        self.assertFalse("image" in p)
if __name__=="__main__":unittest.main()
