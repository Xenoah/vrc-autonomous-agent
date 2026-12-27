import unittest,json
from live_skill_evidence import *
class TestEvidence(unittest.TestCase):
    def setUp(self):self.events=json.loads((P/"results"/"real-transitions.json").read_text(encoding="utf-8-sig"));self.t=learn(self.events)
    def test_no_unknown_credit(self):
        v=next(x for x in self.t if x["action"]=="w_tap")
        self.assertEqual(v["verified"],0);self.assertEqual(v["unknown"],2)
    def test_caution_not_ranked(self):
        self.assertEqual(recommend(self.t,"avatar_menu",{"explore_avatars"}),[])
        self.assertEqual(recommend(self.t,"gameplay",{"click_screen","w_tap"}),[])
    def test_verified(self):
        self.assertEqual(recommend(self.t,"instance_dialog",{"select_invite"})[0]["verified"],2)
        self.assertEqual(recommend(self.t,"instance_dialog",set()),[])
    def test_unknown_history_blocks_proposal(self):
        observed=dict(id="ok",source="skydive_gui_human_label",state="gameplay",action="w_tap",next="translated",outcome="confirmed")
        unknown=[dict(observed,id=f"unknown-{i}",next="unknown",outcome="unverified") for i in range(10)]
        r=learn([observed]+unknown)
        self.assertEqual(r[0]["total"],11)
        self.assertEqual(r[0]["verified"],1)
        self.assertEqual(recommend(r,"gameplay",{"w_tap"}),[])
    def test_historical_shift_escape_is_not_restore(self):
        row=dict(id="historical",source="skydive_gui_human_label",state="gameplay",action="recover_robot_shift_escape",next="robot_restored",outcome="confirmed")
        self.assertEqual(learn([row])[0]["invalid"],1)
    def test_duplicate_and_unknown_action(self):
        with self.assertRaises(ValueError):learn(self.events+[self.events[0]])
        with self.assertRaises(ValueError):learn([dict(self.events[0],action="buy")])
if __name__=="__main__":unittest.main()

