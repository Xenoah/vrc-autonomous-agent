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
    def test_duplicate_and_unknown_action(self):
        with self.assertRaises(ValueError):learn(self.events+[self.events[0]])
        with self.assertRaises(ValueError):learn([dict(self.events[0],action="buy")])
if __name__=="__main__":unittest.main()

