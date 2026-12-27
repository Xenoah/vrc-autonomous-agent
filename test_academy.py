import unittest,threading,time,struct
from academy import *
from core import Osc
class AcademyTest(unittest.TestCase):
    def setUp(self):self.f=Frame(99.9,True,True,True,True,True)
    def test_admission(self):
        self.assertTrue(can_propose(self.f,100,.25))
        for f in [Frame(99.,True,True,True,True,True),Frame(100.1,True,True,True,True,True),Frame(99.9,True,False,True,True,True),Frame(99.9,True,True,True,True,False)]:
            self.assertFalse(can_propose(f,100,.25))
        self.assertFalse(can_propose(self.f,100,.25,True))
        self.assertFalse(can_propose(self.f,100,float('nan')))
    def test_planner_dead_neutral(self):
        self.assertEqual(pulse_lesson(self.f,100,.2,(False,False,False),False)["result"],"stub_neutral")
    def test_partial_and_complete_loss(self):
        self.assertFalse(pulse_lesson(self.f,100,.2,(True,False,True),False)["moving"])
        fail=pulse_lesson(self.f,100,.2,(True,True,True),False)
        self.assertTrue(fail["moving"]);self.assertFalse(fail["credit"])
        self.assertEqual(fail["result"],"manual_recovery_required")
    def test_stop(self):
        self.assertAlmostEqual(pulse_lesson(self.f,100,.2,(False,False,False),stop_at=100.05)["deadline"],100.05)
    def test_fresh_avatar(self):
        self.assertTrue(avatar_lesson("A",10,"A",10.1,True,10.2,10.3))
        for a in [("A",10,"B",10.1,True,10.2,10.3),("A",10,"A",9.9,True,10.2,10.3),("A",10,"A",10.1,False,10.2,10.3),("A",10,"A",10.1,True,10.2,10.9),("A",10,"A",10.1,True,10.5,10.3)]:
            self.assertFalse(avatar_lesson(*a))
    def test_existing_pulse_fake_output(self):
        packets=[];stop=threading.Event();o=Osc(lambda p:packets.append(p))
        t=threading.Thread(target=o.pulse,args=("step_forward",stop,.02));t.start()
        t.join(.8);self.assertFalse(t.is_alive())
        self.assertEqual(len(packets),7)
        self.assertTrue(all(struct.unpack(">f",p[-4:])[0]==0 for p in packets[1:]))
    def test_curriculum(self):
        r=run_curriculum();self.assertEqual(r["neutral_cases"],2000)
        self.assertEqual(r["admission_cases"],384);self.assertEqual(r["avatar_cases"],16)
        self.assertFalse(r["actual_companion_motion_verified"])
if __name__=="__main__":unittest.main(verbosity=2)

