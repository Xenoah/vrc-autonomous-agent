import unittest,numpy as np
from ui_role import signature,role_classify
class HudTest(unittest.TestCase):
    def test_color_state(self):
        g=np.zeros((800,1026,3),dtype=np.uint8);m=g.copy();g[60:105,25:63]=225;m[60:105,25:63]=[0,230,140]
        G=signature(g);M=signature(m)
        self.assertEqual(role_classify(G,G,M),"gameplay");self.assertEqual(role_classify(M,G,M),"quick_menu")
        g[300:700,300:800]=255
        self.assertEqual(role_classify(signature(g),G,M),"gameplay")
        self.assertEqual(role_classify(np.zeros(15),G,M),"unknown")
if __name__=="__main__":unittest.main()
