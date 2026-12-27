import unittest,time
from manual_controller import MotionGuard,manual
from overlay_monitor import Observer
from overlay_layout import header
class ManualOverlayTests(unittest.TestCase):
    def test_guard_requires_supervision(self):
        with self.assertRaises(RuntimeError):manual('forward',.1,False)
        with self.assertRaises(ValueError):manual('look_left',2.,True,True)
    def test_guard_loss_stall(self):
        g=MotionGuard(1);g.last=time.monotonic();start=g.last-1
        self.assertFalse(g.should_stop(start));g.static=5;self.assertTrue(g.should_stop(start));self.assertEqual(g.reason,'movement stalled')
        g.static=0;g.bad=3;self.assertTrue(g.should_stop(start));self.assertEqual(g.reason,'feature loss')
        g.bad=0;g.last-=1;self.assertTrue(g.should_stop(start));self.assertEqual(g.reason,'capture lost')
    def test_local_only_excludes_registry_and_semantic(self):
        with self.assertRaises(ValueError):Observer(1,semantic=True,local_only=True)
        with self.assertRaises(ValueError):Observer(1,atlas=object(),local_only=True)
        with self.assertRaises(ValueError):Observer(1,sign_registry=object(),local_only=True)
        self.assertIn('OFF',header(20,False,'disabled','OFF',False))
if __name__=='__main__':unittest.main()