import tempfile,unittest,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from identity_nav import PatternMap,correspondence,vote,consistent,pick,reacquire,region_vote,same_region
class IdentityNavTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(23)
        self.p=rng.uniform(.20,.78,(120,2)).astype(np.float32)
        self.d=rng.integers(0,256,(120,32),dtype=np.uint8)
        self.a=(self.p,self.d)
        self.b=(self.p+np.float32([.045,0]),self.d)
        self.c=(self.p,rng.integers(0,256,(120,32),dtype=np.uint8))
    def test_stable_ids_and_new_place(self):
        m=PatternMap();a=m.add([self.a,self.a]);self.assertTrue(m.novel([self.b,self.b],a))
        b=m.add([self.b,self.b],a)
        self.assertNotEqual(a,b)
        self.assertTrue(np.array_equal(m.places[a][0].ids,m.places[b][0].ids))
        self.assertEqual(vote(m,[self.a,self.a]),a)
        self.assertEqual(vote(m,[self.b,self.b]),b)
        self.assertIsNone(vote(m,[self.a,self.b]))
    def test_disconnected_or_ambiguous_never_enrolled(self):
        m=PatternMap();a=m.add([self.a,self.a]);self.assertFalse(m.novel([self.c,self.c],a))
        m.add([self.a,self.a],a)
        self.assertIsNone(m.recognize(self.a));self.assertFalse(m.novel([self.a,self.a],a))
    def test_loss_then_recovery(self):
        m=PatternMap();a=m.add([self.a,self.a])
        class Live:
            def admit(self):return True
        with patch('identity_nav.sample',side_effect=[[self.c,self.c,self.c],[self.a,self.a,self.a]]):
            self.assertEqual(reacquire(m,Live(),time.monotonic()+5),a)
    def test_region_not_false_exact(self):
        m=PatternMap();a=m.add([self.a,self.a]);b=m.add([self.a,self.a],a)
        self.assertIsNone(region_vote(m,[self.a]*3))
        m.edges.append([a,b,'right'])
        r=region_vote(m,[self.a]*3)
        self.assertTrue(r.startswith('region:'));self.assertTrue(same_region(r,a));self.assertTrue(same_region(r,b))
        self.assertIsNone(m.recognize(self.a))
    def test_near_region_not_exact(self):
        m=PatternMap();a=m.add([self.a,self.a]);v=(self.p+np.float32([.025,0]),self.d)
        self.assertIsNone(m.recognize(v));self.assertEqual(region_vote(m,[v]*3),'region:'+a)
    def test_persistence_and_epoch(self):
        m=PatternMap();a=m.add([self.a,self.a]);b=m.add([self.b,self.b],a);m.edges.append([a,b,'right'])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'atlas.npz';m.save(path,'epoch')
            n=PatternMap.load(path,'epoch')
            self.assertEqual(n.recognize(self.b),b);self.assertEqual(n.edges,m.edges)
            self.assertEqual(n.serial,m.serial)
            with self.assertRaises(ValueError):PatternMap.load(path,'other')
    def test_unexplored_bounded_choice(self):
        m=PatternMap();a=m.add([self.a,self.a])
        self.assertEqual(pick(m,a,(0,0),{})[3],'right')
        self.assertNotEqual(pick(m,a,(1,0),{})[3],'right')
        self.assertNotEqual(pick(m,a,(0,0),{(a,'right'):1})[3],'right')
if __name__=='__main__':unittest.main()
