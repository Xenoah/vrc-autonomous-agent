import unittest,tempfile,numpy as np
from pathlib import Path
from PIL import Image
from sign_registry import SignRegistry
class SignRegistryTest(unittest.TestCase):
    def test_teacher_only(self):
        with tempfile.TemporaryDirectory() as t:
            rng=np.random.default_rng(22);a=Image.fromarray(rng.integers(0,256,(128,256),dtype=np.uint8));b=Image.fromarray(rng.integers(0,256,(128,256),dtype=np.uint8))
            r=SignRegistry("world",Path(t))
            self.assertFalse(r.verify(a))
            with self.assertRaises(ValueError):r.add(a)
            r.add(a,True);self.assertTrue(r.verify(a));self.assertFalse(r.verify(b))
            self.assertTrue(SignRegistry("world",Path(t)).verify(a));self.assertFalse(SignRegistry("other",Path(t)).verify(a))
    def test_locate_known_sign_in_scene(self):
        with tempfile.TemporaryDirectory() as t:
            rng=np.random.default_rng(31);a=rng.integers(0,256,(120,140),dtype=np.uint8);frame=np.zeros((480,640),dtype=np.uint8);frame[110:230,230:370]=a
            r=SignRegistry("world",Path(t));r.add(Image.fromarray(a),True,["exit"])
            h=r.detect(Image.fromarray(frame));self.assertEqual(len(h),1)
            self.assertEqual(h[0]["cues"],["exit"]);self.assertAlmostEqual(h[0]["box"][0],230/640,places=2)
            self.assertEqual(r.detect(Image.fromarray(rng.integers(0,256,(480,640),dtype=np.uint8))),[])
    def test_known_object_never_ocr(self):
        with tempfile.TemporaryDirectory() as t:
            a=np.random.default_rng(34).integers(0,256,(120,140),dtype=np.uint8);frame=np.zeros((480,640),dtype=np.uint8);frame[110:230,230:370]=a
            r=SignRegistry("world",Path(t));r.add(Image.fromarray(a),True,["exit"],kind="vending_machine",ocr_label="EXIT")
            self.assertFalse(r.verify(Image.fromarray(a)))
            hit=r.detect(Image.fromarray(frame))[0]
            self.assertEqual(hit["kind"],"vending_machine");self.assertEqual(hit["cues"],[]);self.assertIsNone(hit["ocr_label"])
if __name__=="__main__":unittest.main()
