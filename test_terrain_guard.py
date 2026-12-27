import unittest,numpy as np,cv2
from terrain_guard import ground_signature,floor_hint,grade_vertical,grade_step
class TerrainTest(unittest.TestCase):
    def test_unknown_and_teacher(self):
        a=cv2.GaussianBlur(np.random.default_rng(21).random((240,320),dtype=np.float32),(3,3),0)
        self.assertEqual(floor_hint(a)["state"],"UNKNOWN_FLOOR")
        self.assertEqual(floor_hint(a,[ground_signature(a)["vec"]])["state"],"KNOWN_FLOOR_APPEARANCE")
        self.assertEqual(floor_hint(np.zeros_like(a))["state"],"EDGE_OR_UNKNOWN")
        self.assertFalse(floor_hint(a,[ground_signature(a)["vec"]])["motion_allowed"])
    def test_vertical(self):
        base={"tracking_coverage":.98,"max_missing_pairs":1,"stop":True,"vertical_excursion_px":15,"vertical_net_px":0}
        self.assertEqual(grade_vertical(base)["state"],"JUMP_RETURNED_VISUAL")
        self.assertEqual(grade_vertical({**base,"vertical_net_px":6})["state"],"HIGHER_LANDING_HINT")
        self.assertEqual(grade_vertical({**base,"vertical_net_px":-6})["state"],"LOWER_LANDING_OR_FALL_HINT")
        self.assertEqual(grade_vertical({**base,"stop":False,"vertical_net_px":-12})["state"],"FALL_OR_UNSTABLE_HINT")
        self.assertFalse(grade_vertical({**base,"vertical_net_px":8},True)["traversable"])
        self.assertEqual(grade_vertical({**base,"tracking_coverage":.4})["state"],"UNVERIFIED")
    def test_translation_confounds_vertical(self):
        d=grade_step({"tracking_coverage":1.,"max_missing_pairs":0,"stop":True,"vertical_excursion_px":17.7,"vertical_net_px":-4.98})
        self.assertEqual(d["state"],"JUMP_OBSERVED_TRANSLATION_AMBIGUOUS")
        self.assertFalse(d["traversable"])
if __name__=="__main__":unittest.main()
