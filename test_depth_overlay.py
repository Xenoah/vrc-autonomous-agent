import unittest,dataclasses
import numpy as np
from depth_overlay import Packet,primitives,color
class OverlayTests(unittest.TestCase):
    def setUp(self):
        d=np.full((48,64),1.7,np.float32)
        self.p=Packet(d,np.ones(d.shape,bool),5,"e",(640,480),10.0,"verified_live_depth",True)
    def get(self,p=None,**kw):
        params=dict(frame_id=5,epoch="e",viewport=(640,480),now=10.1)
        params.update(kw);return primitives(p or self.p,**params)
    def test_fresh(self):
        self.assertGreater(len(self.get()),0);self.assertNotEqual(color(.3),color(5))
    def test_no_fake_or_stale(self):
        for p in (dataclasses.replace(self.p,source="synthetic"),dataclasses.replace(self.p,calibrated_and_screen_aligned=False)):
            self.assertEqual(self.get(p),[])
        for kw in (dict(frame_id=6),dict(epoch="other"),dict(now=10.3),dict(viewport=(800,480))):
            self.assertEqual(self.get(**kw),[])
    def test_unknown_and_edge_not_filled(self):
        d=self.p.depth.copy();d[:,:24]=np.nan;d[:,36:]=5
        p=dataclasses.replace(self.p,depth=d)
        for x,y,X,Y,c in self.get(p):
            self.assertGreaterEqual(x,24/63);self.assertFalse(x<36/63<X)
if __name__=="__main__":unittest.main()

