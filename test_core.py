import unittest,tempfile,pathlib,time,threading,json,struct,io,wave
from core import *
class T(unittest.TestCase):
    def setUp(self):self.l=Learner();self.g=Guard(self.l);self.now=time.monotonic()
    def tearDown(self):self.l.close()
    def ob(self,scene='clear',safe=True,cf=1,stamp=None):return Observation(scene,safe,cf,'test',self.now if stamp is None else stamp)
    def test_guard_matrix(self):
        for scene in SCENES:
            for goal in GOALS:
                for confidence in (0,.79,.8,1):
                    for age in (0,7,9):
                        for consent in (False,True):
                            o=self.ob(scene,scene=='clear',confidence,self.now-age);a=self.g.allowed(o,goal,consent,self.now)
                            if not consent or age>8 or confidence<.8 or goal in {'conversation','stop'} or scene in {'edge','menu','unknown'}:self.assertFalse(a&MOVES)
                            if 'step_forward' in a:self.assertEqual((scene,goal),('clear','explore'))
    def test_parser(self):
        for bad in ({'action':'shell'},{'action':'reply','command':'foo'}):
            with self.assertRaises(ValueError):Plan.parse(bad)
        self.assertEqual(Plan.parse({'action':'reply','reply':' hi '}).reply,'hi')
    def test_obs(self):
        self.assertFalse(Observation.from_dict({'scene':'edge','safe_forward':True,'confidence':1}).safe_forward)
        self.assertEqual(Observation.from_dict({'confidence':float('nan')}).confidence,0)
    def test_learning(self):
        old=self.l.trust('clear','explore','step_forward')
        for _ in range(5):self.l.record('clear','explore','step_forward',True)
        self.assertGreater(self.l.trust('clear','explore','step_forward'),old)
        for _ in range(30):self.l.record('clear','explore','step_forward',False)
        self.assertNotIn('step_forward',self.g.allowed(self.ob(),'explore',now=self.now))
        for _ in range(30):self.l.record('edge','explore','step_forward',True)
        self.assertNotIn('step_forward',self.g.allowed(self.ob('edge'),'explore',now=self.now))
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'db';a=Learner(p);a.record('clear','explore','look_left',True);a.close()
            b=Learner(p);self.assertEqual(b.counts('clear','explore','look_left'),(1,0));self.assertEqual(b.counts('unknown','explore','look_left'),(0,0));b.reset();self.assertEqual(b.counts('clear','explore','look_left'),(0,0));b.close()
    def test_sim(self):
        done,t=run_sim(self.l);self.assertTrue(done);self.assertLessEqual(len(t),20);self.assertTrue(all(x['success'] for x in t))
    def test_bad_planner(self):
        done,t=run_sim(self.l,lambda o,a,r:Plan('step_forward'),10);self.assertFalse(done);self.assertTrue(any(x['action']=='observe' for x in t))
    def test_osc(self):
        p=osc_packet('/input/Vertical',.25);self.assertEqual(len(p)%4,0);self.assertEqual(struct.unpack('>f',p[-4:])[0],.25)
        with self.assertRaises(ValueError):osc_packet('/input/Voice',1.0)
        with self.assertRaises(ValueError):osc_packet('/input/Vertical',1.1)
    def test_pulse_reset(self):
        p=[];o=Osc(p.append);e=threading.Event();e.set();self.assertFalse(o.pulse('step_forward',e));self.assertEqual(p,[])
        self.assertTrue(o.pulse('step_forward',threading.Event(),.001));self.assertEqual(len(p),7);self.assertEqual(struct.unpack('>f',p[-1][-4:])[0],0)
    def test_chat_limiter(self):
        p=[];o=Osc(p.append);self.assertTrue(o.chat('test',4));self.assertFalse(o.chat('test',5));self.assertTrue(o.chat('test',8));self.assertIn(b'[AI Muse]',p[0])
    def test_session(self):
        s=Session();self.assertRaises(PermissionError,s.arm,False);ep,e=s.arm(True,0);self.assertTrue(s.active(ep,899));self.assertFalse(s.active(ep,900));s.stop();self.assertTrue(e.is_set());self.assertFalse(s.active(ep))
    def test_echo(self):
        s=Session();s.arm(True,0);s.remember_reply('こんにちは',1);self.assertFalse(s.accept('こんにちは',2));self.assertFalse(s.accept('こんにちは！',2.1));self.assertFalse(s.accept('',2.2));self.assertTrue(s.accept('天気は',3));self.assertFalse(s.accept('天気は',4))
    def test_brain(self):
        b=Brain(lambda *a,**k:json.dumps({'content':'hello'}).encode())
        self.assertEqual(b.plan('hello',self.ob(),'conversation',{'reply'},[]).reply,'hello')
        b=Brain(lambda *a,**k:json.dumps({'content':'shell'}).encode())
        self.assertEqual(b.plan('walk',self.ob(),'explore',{'step_forward','observe'},[]).action,'observe')
        b=Brain(lambda *a,**k:json.dumps({'content':'step_forward'}).encode())
        self.assertEqual(b.plan('walk',self.ob(),'explore',{'step_forward','observe'},[]).action,'step_forward')
    def test_vision(self):
        b=Brain();self.assertRaises(ValueError,b.vision,b'not an image')
        b=Brain(lambda *a,**k:json.dumps({'choices':[{'message':{'content':'{"scene":"edge","confidence":0.9,"safe_forward":true}'}}]}).encode())
        self.assertFalse(b.vision(b'\x89PNG\r\n\x1a\nsample').safe_forward)
    def test_tts(self):
        f=io.BytesIO()
        with wave.open(f,'wb') as w:w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(b'\0\0'*1600)
        self.assertEqual(Brain(lambda *a,**k:f.getvalue()).tts('hello'),f.getvalue())
    def test_goal(self):
        self.assertEqual(goal_type('緊急停止'),'stop');self.assertEqual(goal_type('歩いてみて'),'explore');self.assertEqual(goal_type('こんにちは'),'conversation')
if __name__=='__main__':unittest.main(verbosity=2)
