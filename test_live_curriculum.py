import unittest
import numpy as np
from live_curriculum import classify,distance
class CurriculumTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(23);self.game=rng.random((120,160)).astype(np.float32);self.menu=self.game.copy();self.menu[30:100,45:115]=.08
    def test_known(self):
        self.assertEqual(classify(self.game,self.game,self.menu)[0],"gameplay");self.assertEqual(classify(self.menu,self.game,self.menu)[0],"quick_menu")
    def test_small_animation(self):
        moved=self.menu.copy();moved[35:45,50:60]=1
        self.assertEqual(classify(moved,self.game,self.menu)[0],"quick_menu")
    def test_same_template_rejected(self):
        self.assertEqual(classify(self.game,self.game,self.game)[0],"unknown")
    def test_drift(self):
        self.assertEqual(classify(np.ones_like(self.game),self.game,self.menu)[0],"unknown")
if __name__=="__main__":unittest.main()
