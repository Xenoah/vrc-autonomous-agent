import tempfile,unittest
from pathlib import Path
from depth_atlas import demo_views,MarkerAtlas,visible_mesh
from depth_archive import archive,restore
import numpy as np
class ArchiveTest(unittest.TestCase):
    def test_roundtrip_depth_and_marker_ids(self):
        c,v=demo_views(9);a=MarkerAtlas("synthetic");mesh=visible_mesh(c,v);a.update(mesh,"synthetic")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"atlas.npz";archive(p,c,v,a)
            c2,v2,a2=restore(p,"synthetic")
            self.assertEqual(c,c2)
            self.assertTrue(np.array_equal(v[0].depth,v2[0].depth,equal_nan=True))
            self.assertEqual(a.checkpoint(),a2.checkpoint())
            self.assertTrue(np.array_equal(mesh["faces"],visible_mesh(c2,v2)["faces"]))
            with self.assertRaises(ValueError):restore(p,"other")
if __name__=="__main__":unittest.main()

