import unittest,numpy as np
from overlay_monitor import audit_tiles,audit_marker_present
class IsolationTest(unittest.TestCase):
    def test_marker(self):
        a=np.zeros((480,640,3),dtype=np.uint8)
        self.assertFalse(audit_marker_present(a))
        for x,y,X,Y,c in audit_tiles(640,480):a[y:Y,x:X]=c
        self.assertTrue(audit_marker_present(a))
        a[:350]=0 # marker is in lower portion, no desktop-wide capture
        self.assertTrue(audit_marker_present(a))
if __name__=="__main__":unittest.main()
