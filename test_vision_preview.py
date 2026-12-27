import unittest,tempfile,json
from pathlib import Path
from map_preview import vision_preview
class TestVisionPreview(unittest.TestCase):
    def test_numeric_only_and_stale(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/"vision-status.json"
            d={"updated":100.0,"captured_window_only":True,"points":[[.2,.3]],"flow_px":[1,2],"state":"TRACK","processing_ms":4,"sample_fps":5,"track_inliers":10,"raw_images":"must not leak","pose":{"translation_unit":[1,0,0],"rotation_matrix":[[1,0,0],[0,1,0],[0,0,1]]}}
            p.write_text(json.dumps(d))
            x=vision_preview(root,101);self.assertTrue(x["active"]);self.assertEqual(x["pose"]["rotation_deg"],[0,0,0]);self.assertNotIn("raw_images",x)
            self.assertFalse(vision_preview(root,103)["active"]);self.assertIsNone(vision_preview(root,103)["pose"])
            d["points"]=[[1.3,.2]];p.write_text(json.dumps(d));self.assertFalse(vision_preview(root,101)["active"])
            d["points"]=[[.2,.3]];d["captured_window_only"]=False;p.write_text(json.dumps(d));self.assertFalse(vision_preview(root,101)["active"])
    def test_missing(self):
        with tempfile.TemporaryDirectory() as t:self.assertFalse(vision_preview(Path(t),1)["active"])
