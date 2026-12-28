import unittest,dataclasses,json
from ui_autonomy import Snapshot,run_cycle,muse,replay,rule
class UIAutonomy(unittest.TestCase):
    def setUp(self):
        self.now=10.;self.role="gameplay";self.sent=0;self.s=Snapshot("gameplay","e",1,"g",10,True)
    def obs(self):return dataclasses.replace(self.s,role=self.role,stamp=self.now)
    def act(self,a,before,expires):
        self.sent+=1;self.role="quick_menu" if self.role=="gameplay" else "gameplay";return self.obs()
    def run_one(self,plan=rule,obs=None,act=None,stop=lambda:False):
        return run_cycle(obs or self.obs,plan,act or self.act,clock=lambda:self.now,stop=stop)
    def test_roundtrip(self):
        self.assertEqual(self.run_one()["state"],"VERIFIED");self.assertEqual(self.run_one()["state"],"VERIFIED");self.assertEqual(self.sent,2)
    def test_stale_decision(self):
        def plan(s,a):self.now+=26;return a[0]
        self.assertEqual(self.run_one(plan)["state"],"STOPPED");self.assertEqual(self.sent,0)
    def test_changed_world(self):
        def plan(s,a):self.s=dataclasses.replace(s,epoch="e2");return a[0]
        self.assertEqual(self.run_one(plan)["state"],"REVIEW");self.assertEqual(self.sent,0)
    def test_changed_role(self):
        def plan(s,a):self.role="quick_menu";return a[0]
        self.assertEqual(self.run_one(plan)["state"],"REVIEW");self.assertEqual(self.sent,0)
    def test_foreground_or_isolation_lost(self):
        def plan(s,a):self.s=dataclasses.replace(s,ready=False);return a[0]
        self.assertEqual(self.run_one(plan)["state"],"REVIEW");self.assertEqual(self.sent,0)
    def test_generation_change(self):
        def plan(s,a):self.s=dataclasses.replace(s,generation="new");return a[0]
        self.assertEqual(self.run_one(plan)["state"],"REVIEW");self.assertEqual(self.sent,0)
    def test_pid_change(self):
        def plan(s,a):self.s=dataclasses.replace(s,pid=2);return a[0]
        self.assertEqual(self.run_one(plan)["state"],"REVIEW");self.assertEqual(self.sent,0)
    def test_invalid_and_wait(self):
        for a in ("RUN_SCRIPT","CLOSE_QUICK_MENU",None,{}):
            self.assertEqual(self.run_one(lambda *x:a)["state"],"REVIEW")
        self.assertEqual(self.run_one(lambda *x:"WAIT")["state"],"WAIT");self.assertEqual(self.sent,0)
    def test_post_mismatch(self):
        def act(a,b,expires):self.sent+=1;return self.obs()
        self.assertEqual(self.run_one(act=act)["state"],"REVIEW");self.assertEqual(self.sent,1)
    def test_act_exception_no_retry(self):
        def act(a,b,expires):self.sent+=1;raise RuntimeError()
        self.assertTrue(self.run_one(act=act)["possible_input"]);self.assertEqual(self.sent,1)
    def test_stop_after_plan(self):
        latched=[False]
        def plan(s,a):latched[0]=True;return a[0]
        self.assertEqual(self.run_one(plan,stop=lambda:latched[0])["state"],"STOPPED");self.assertEqual(self.sent,0)
    def test_stale_snapshot(self):
        self.assertEqual(self.run_one(obs=lambda:dataclasses.replace(self.s,stamp=0))["state"],"REVIEW");self.assertEqual(self.sent,0)
    def test_muse_adapter_strict(self):
        def req(port,path,body,**kw):
            self.assertEqual((port,path),(23865,"/completion"));self.assertIn("grammar",body)
            return json.dumps({"content":"OPEN_QUICK_MENU"}).encode()
        self.assertEqual(muse(self.s,("OPEN_QUICK_MENU","WAIT"),req),"OPEN_QUICK_MENU")
        with self.assertRaises(ValueError):muse(self.s,("WAIT",),req)
    def test_replay_input_free(self):
        r=replay(rule);self.assertFalse(r["input_sent"]);self.assertTrue(all(x["matched"] for x in r["rows"]))
if __name__=="__main__":unittest.main()

