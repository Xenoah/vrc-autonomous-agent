import unittest
from live_learning import aggregate
class LearningTest(unittest.TestCase):
    def row(self,i,action,grade="matched"):
        return dict(source="tool_live",input_sent=True,id=str(i),action=action,grade=grade,capture_before_after=True,metric_position=False)
    def test_no_motion_promotion(self):
        r=aggregate([self.row(i,"osc_move_forward") for i in range(4)])["osc_move_forward"]
        self.assertTrue(r["recent_three_verified"]);self.assertFalse(r["private_rehearsal_eligible"]);self.assertFalse(r["metric_navigation_eligible"])
    def test_menu_promotion(self):
        r=aggregate([self.row(i,"osc_quick_menu_toggle") for i in range(4)])["osc_quick_menu_toggle"]
        self.assertTrue(r["private_rehearsal_eligible"])
    def test_unknown_retained(self):
        r=aggregate([self.row(1,"osc_quick_menu_toggle","unverified"),self.row(2,"osc_quick_menu_toggle")])["osc_quick_menu_toggle"]
        self.assertEqual(r["uncertain"],1);self.assertFalse(r["private_rehearsal_eligible"])
if __name__=="__main__":unittest.main()
