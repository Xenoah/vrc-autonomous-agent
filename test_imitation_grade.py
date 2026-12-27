import unittest,numpy as np,tempfile,json
from pathlib import Path
from imitation_grade import grade
from map_preview import cloud_preview
class TrajectoryTest(unittest.TestCase):
    def test_visual_only(self):
        a=np.tile([1,0,.1,.2,0],(12,1))
        r=grade(a,a,same_landmark=True,stopped_teacher=True,stopped_student=True,metric=True)
        self.assertEqual(r["grade"],"visual_trajectory_match");self.assertFalse(r["promote"]);self.assertFalse(r["metric"])
        self.assertEqual(grade(a,-a,same_landmark=True,stopped_teacher=True,stopped_student=True)["grade"],"mismatch")
        self.assertEqual(grade(a,a,same_landmark=False,stopped_teacher=True,stopped_student=True)["grade"],"unverified")
    def test_merged_preview(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/"merged-cloud-test.json").write_text(json.dumps({"points":[[1,2,3],[2,3,4]],"scans":2,"registered_links":1,"metric":False,"point_descriptors":[[0]*32]}))
            result=cloud_preview(p)["clouds"][0]
            self.assertTrue(result["is_atlas"]);self.assertNotIn("point_descriptors",result)
if __name__=="__main__":unittest.main()
