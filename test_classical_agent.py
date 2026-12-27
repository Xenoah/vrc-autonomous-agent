import unittest
from classical_agent import *
class TestClassical(unittest.TestCase):
    def test_safe_path(self):self.assertEqual(scenario("clear")["decision"]["action"],"STEP")
    def test_refuse(self):
        for x in ("cliff","avatar","stale","unknown","shop","public"):
            d=scenario(x);self.assertEqual(d["decision"]["action"],"STOP");self.assertFalse(d["live_motion"])
    def test_gate(self):
        good=Snapshot(.1,True,True,1,True,True,"floor",True,True,True,True)
        self.assertEqual(gate(good,"travel").action,"JOIN_PROPOSAL")
        self.assertEqual(gate(good,"avatar").action,"CHANGE_PROPOSAL")
        self.assertEqual(gate(Snapshot(.1,True,True,1,False,False,"floor"),"navigate").action,"STOP")
        self.assertEqual(gate(Snapshot(.1,True,True,1,True,True,"floor"),"avatar").action,"STOP")
    def test_all_skills(self):
        for k in TASKS:self.assertTrue(skill_steps(k)["success"])
if __name__=="__main__":unittest.main()

