import unittest
from overlay_layout import label,header,label_position
from semantic_perception import navigation_label
class LayoutTest(unittest.TestCase):
    def test_colors_and_honest_confidence(self):
        l,c=label({"kind":"avatar","confidence":.99});self.assertEqual(c,"#00e5ff");self.assertNotIn("99%",l)
        self.assertIn("99%",label({"kind":"avatar","confidence":.99,"confidence_calibrated":True})[0])
        self.assertEqual(label({"kind":"navigation_sign","ocr_label":"\u4e2d\u592e\u53e3 \u2192"})[1],"#ffe500")
        self.assertEqual(label({"kind":"vending_machine"})[1],"#37f000")
        self.assertIsNone(label({"kind":"advertisement"}));self.assertIn("4.5 FPS",header(4.5,True,"disabled","TRACK"))
        self.assertEqual(label_position(900,0,1000,200,1000,800,150,20),(838,3))
    def test_ocr_wayfinding(self):
        self.assertEqual(navigation_label(["\u4e2d\u592e\u53e3 \u2192"]),"\u4e2d\u592e\u53e3 \u2192")
        self.assertIsNone(navigation_label(["EXIT","BUY NOW 50%"]))
        self.assertIsNone(navigation_label(["USERNAME123"]))
if __name__=="__main__":unittest.main()
