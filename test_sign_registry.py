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
if __name__=="__main__":unittest.main()
