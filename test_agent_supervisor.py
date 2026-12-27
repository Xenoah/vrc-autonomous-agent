import unittest,numpy as np
from agent_supervisor import Admission,execute_segment,expected_route,curriculum_plan,role_signature,role_classify
READY={"foreground":True,"osc_listener":True,"stable":True,"gameplay":True}
permit=Admission(True,True,True,True,True,True)
def good(x):return {"actual":expected_route([x])[0],"stop":True,"tracking_coverage":.96,"max_missing_pairs":1}
class SupervisorTest(unittest.TestCase):
    def test_no_handoff(self):
        called=[];x=execute_segment(["forward"],Admission(),lambda:READY,lambda a:called.append(a))
        self.assertEqual(x["state"],"WAIT_HANDOFF");self.assertEqual(called,[])
    def test_good(self):
        r=execute_segment(["forward","right","backward","left"],permit,lambda:READY,good)
        self.assertEqual(r["state"],"COMPLETE_SEGMENT");self.assertEqual(r["matched"],4);self.assertFalse(r["metric"])
    def test_uncertain(self):
        called=[]
        def act(a):called.append(a);return {"actual":"unknown","stop":True,"tracking_coverage":.95,"max_missing_pairs":1}
        r=execute_segment(["forward","right"],permit,lambda:READY,act)
        self.assertEqual(called,["forward"]);self.assertEqual(r["state"],"REVIEW")
    def test_no_view_no_input(self):
        called=[];r=execute_segment(["left"],permit,lambda:{**READY,"foreground":False},lambda x:called.append(x))
        self.assertFalse(r["input_sent"]);self.assertEqual(called,[])
    def test_stop_and_exception(self):
        called=[];r=execute_segment(["left"],permit,lambda:READY,lambda x:called.append(x),stop=lambda:True)
        self.assertEqual(r["state"],"STOPPED");self.assertEqual(called,[])
        def fail(a):raise RuntimeError()
        r=execute_segment(["left","right"],permit,lambda:READY,fail);self.assertTrue(r["possible_input"]);self.assertEqual(r["state"],"REVIEW")
    def test_untracked_and_not_neutral(self):
        for k,v in [("tracking_coverage",.4),("stop",False),("max_missing_pairs",4)]:
            r=execute_segment(["look_left","look_right"],permit,lambda:READY,lambda x:{**good(x),k:v})
            self.assertEqual(r["state"],"REVIEW");self.assertEqual(r["attempts"],1)
    def test_role_signature(self):
        g=role_signature(np.zeros((120,160)));m=role_signature(np.ones((120,160)))
        self.assertEqual(role_classify(g,g,m),"gameplay")
        self.assertEqual(role_classify(m,g,m),"quick_menu")
        self.assertEqual(role_classify(np.full(49,.5),g,m),"unknown")
        self.assertEqual(role_classify(g,g,g),"unknown")
    def test_single_jump(self):
        self.assertEqual(expected_route(["jump"]),["jump_visual"])
        with self.assertRaises(ValueError):expected_route(["jump","forward"])
        r=execute_segment(["jump"],permit,lambda:READY,good)
        self.assertEqual(r["matched"],1)
    def test_route_and_plan(self):
        with self.assertRaises(ValueError):expected_route(["forward"]*5)
        self.assertFalse(curriculum_plan([])["motion_authorized"])
if __name__=="__main__":unittest.main()
