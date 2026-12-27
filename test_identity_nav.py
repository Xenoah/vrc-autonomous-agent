import tempfile,unittest,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from identity_nav import PatternMap,correspondence,vote,consistent,pick,reacquire,region_vote,same_region,explore,blocked_feedback,expected_places
class IdentityNavTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(23)
        self.p=rng.uniform(.20,.78,(120,2)).astype(np.float32)
        self.d=rng.integers(0,256,(120,32),dtype=np.uint8)
        self.a=(self.p,self.d)
        self.b=(self.p+np.float32([.045,0]),self.d)
        self.c=(self.p,rng.integers(0,256,(120,32),dtype=np.uint8))
    def test_stable_ids_and_new_place(self):
        m=PatternMap();a=m.add([self.a,self.a]);self.assertTrue(m.novel([self.b,self.b],a))
        b=m.add([self.b,self.b],a)
        self.assertNotEqual(a,b)
        self.assertTrue(np.array_equal(m.places[a][0].ids,m.places[b][0].ids))
        self.assertEqual(vote(m,[self.a,self.a]),a)
        self.assertEqual(vote(m,[self.b,self.b]),b)
        self.assertIsNone(vote(m,[self.a,self.b]))
    def test_disconnected_or_ambiguous_never_enrolled(self):
        m=PatternMap();a=m.add([self.a,self.a]);self.assertFalse(m.novel([self.c,self.c],a))
        m.add([self.a,self.a],a)
        self.assertIsNone(m.recognize(self.a));self.assertFalse(m.novel([self.a,self.a],a))
    def test_loss_then_recovery(self):
        m=PatternMap();a=m.add([self.a,self.a])
        class Live:
            def admit(self):return True
        with patch('identity_nav.sample',side_effect=[[self.c,self.c,self.c],[self.a,self.a,self.a]]):
            self.assertEqual(reacquire(m,Live(),time.monotonic()+5),a)
    def test_region_not_false_exact(self):
        m=PatternMap();a=m.add([self.a,self.a]);b=m.add([self.a,self.a],a)
        self.assertIsNone(region_vote(m,[self.a]*3))
        m.edges.append([a,b,'right'])
        r=region_vote(m,[self.a]*3)
        self.assertTrue(r.startswith('region:'));self.assertTrue(same_region(r,a));self.assertTrue(same_region(r,b))
        self.assertIsNone(m.recognize(self.a))
    def test_near_region_not_exact(self):
        m=PatternMap();a=m.add([self.a,self.a]);v=(self.p+np.float32([.025,0]),self.d)
        self.assertIsNone(m.recognize(v));self.assertEqual(region_vote(m,[v]*3),'region:'+a)
    def test_persistence_and_epoch(self):
        m=PatternMap();a=m.add([self.a,self.a]);b=m.add([self.b,self.b],a);m.edges.append([a,b,'right'])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'atlas.npz';m.save(path,'epoch')
            n=PatternMap.load(path,'epoch')
            self.assertEqual(n.recognize(self.b),b);self.assertEqual(n.edges,m.edges)
            self.assertEqual(n.serial,m.serial)
            with self.assertRaises(ValueError):PatternMap.load(path,'other')
    def test_unexplored_bounded_choice(self):
        m=PatternMap();a=m.add([self.a,self.a])
        self.assertEqual(pick(m,a,(0,0),{})[3],'right')
        self.assertNotEqual(pick(m,a,(1,0),{})[3],'right')
        self.assertNotEqual(pick(m,a,(0,0),{(a,'right'):1})[3],'right')

    def test_prior_does_not_override_vision(self):
        m=PatternMap();a=m.add([self.a]*3);b=m.add([self.b]*3,a);m.edges.append([a,b,'right'])
        self.assertEqual(expected_places(m,a,'right'),{a,b})
        self.assertEqual(vote(m,[self.b]*3,{a}),b)
        self.assertIsNone(vote(m,[self.c]*3,{a}))
    def test_blocked_feedback_needs_valid_observation(self):
        r={'stop':True,'tracking_coverage':.98,'max_missing_pairs':1}
        self.assertTrue(blocked_feedback([self.a]*3,[self.a]*3,r))
        self.assertFalse(blocked_feedback([self.a]*3,[self.b]*3,r))
        self.assertFalse(blocked_feedback([self.a]*3,None,r))
        self.assertFalse(blocked_feedback([self.a]*3,[self.a]*3,dict(r,tracking_coverage=.1)))
        self.assertFalse(blocked_feedback([self.a]*3,[self.a]*3,dict(r,stop=False)))
    def test_lost_frame_recovers_and_continues(self):
        calls=[]
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):
                calls.append(a)
                return {'actual':'move_'+a+'_visual','stop':True,'tracking_coverage':1,'max_missing_pairs':0},None
        with tempfile.TemporaryDirectory() as folder, patch('identity_nav.publish_status') as status:
            path=Path(folder)/'atlas.npz'
            with patch('identity_nav.sample',side_effect=[[self.a]*3,ValueError('lost'),[self.c]*3,[self.a]*3,[self.b]*3,[self.b]*3,[self.a]*3]):
                r=explore(Live(),30,2,path)
            self.assertEqual(r['state'],'COMPLETE')
            self.assertEqual(r['verified_steps'],2)
            self.assertEqual(r['recovered'],1)
            self.assertEqual(len(calls),2)
            self.assertTrue(any(x.args[0]=='RELOCALIZING' for x in status.call_args_list))
    def test_after_action_loss_recovers_before_next_input(self):
        calls=[]
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):
                calls.append(a)
                return {'actual':'move_'+a+'_visual','stop':True,'tracking_coverage':1,'max_missing_pairs':0},None
        def observe(*_):
            n=len(calls)
            if n==1 and not observe.lost:
                observe.lost=True;raise ValueError('lost after move')
            return [self.a]*3
        observe.lost=False
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'),patch('identity_nav.sample',side_effect=observe):
            r=explore(Live(),30,2,Path(folder)/'atlas.npz')
        self.assertEqual(r['state'],'COMPLETE');self.assertEqual(r['recovered'],1);self.assertEqual(len(calls),2)
    def test_total_loss_never_sends_commands(self):
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):raise AssertionError('blind input')
        seen=[False]
        def observe(*_):
            if not seen[0]:seen[0]=True;return [self.a]*3
            raise ValueError('blank')
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'),patch('identity_nav.sample',side_effect=observe):
            r=explore(Live(),30,2,Path(folder)/'atlas.npz')
        self.assertEqual(r['state'],'REVIEW');self.assertEqual(r['verified_steps'],0)
    def test_collision_avoids_direction(self):
        calls=[]
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):
                calls.append(a)
                return {'actual':'unknown' if len(calls)==1 else 'move_'+a+'_visual','stop':True,'tracking_coverage':1,'max_missing_pairs':0},None
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'),patch('identity_nav.sample',return_value=[self.a]*3):
            r=explore(Live(),30,1,Path(folder)/'atlas.npz')
        self.assertEqual(r['state'],'COMPLETE');self.assertEqual(r['blocked_candidates'],1)
        self.assertEqual(calls,['right','left']);self.assertEqual(r['command_offset'],[-1,0])
    def test_deadline_reports_partial(self):
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):raise AssertionError('deadline')
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'),patch('identity_nav.sample',return_value=[self.a]*3),patch('identity_nav.time.monotonic',side_effect=[0,10]):
            r=explore(Live(),1,4,Path(folder)/'atlas.npz')
        self.assertEqual(r['state'],'PARTIAL');self.assertEqual(r['requested_steps'],4);self.assertEqual(r['verified_steps'],0)
    def test_resume_keeps_offset(self):
        calls=[]
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):
                calls.append(a)
                return {'actual':'move_'+a+'_visual','stop':True,'tracking_coverage':1,'max_missing_pairs':0},None
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'),patch('identity_nav.sample',return_value=[self.a]*3):
            path=Path(folder)/'atlas.npz'
            first=explore(Live(),30,1,path)
            self.assertEqual(first['command_offset'],[1,0])
            second=explore(Live(),30,1,path,resume=True)
            self.assertEqual(calls,['right','left'])
            self.assertEqual(second['command_offset'],[0,0])
    def test_pending_never_recentered(self):
        m=PatternMap();a=m.add([self.a]*3)
        m.checkpoint={'origin':[a],'node':a,'offset':[0,0],'pending':[1,0]}
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):raise AssertionError('unconfirmed pulse')
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'),patch('identity_nav.sample',return_value=[self.a]*3):
            path=Path(folder)/'atlas.npz';m.save(path,'epoch')
            r=explore(Live(),30,1,path,resume=True)
        self.assertEqual(r['state'],'REVIEW')

    def test_unexpected_known_warp_does_not_commit_edge_or_offset(self):
        m=PatternMap();a=m.add([self.a]*3);b=m.add([self.b]*3,a)
        cview=(self.p+np.float32([0,.075]),self.d)
        c=m.add([cview]*3,a);m.edges.append([a,b,'right'])
        m.checkpoint={'origin':[a],'node':a,'offset':[0,0],'pending':None,'attempts':[],'blocked':[]}
        calls=[]
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):
                calls.append(a)
                return {'actual':'move_'+a+'_visual','stop':True,'tracking_coverage':1,'max_missing_pairs':0},None
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'):
            path=Path(folder)/'atlas.npz';m.save(path,'epoch')
            with patch('identity_nav.sample',side_effect=[[self.a]*3,[self.a]*3,ValueError('warp'),[cview]*3]):
                r=explore(Live(),30,2,path,resume=True)
            restored=PatternMap.load(path,'epoch')
            self.assertEqual(r['state'],'REVIEW')
            self.assertEqual(r['verified_steps'],0);self.assertEqual(r['command_offset'],[0,0])
            self.assertEqual(r['predicted_offset'],[1,0]);self.assertTrue(r['unverified_relocalization'])
            self.assertEqual(calls,['right']);self.assertEqual(restored.edges,[[a,b,'right']])
            self.assertEqual(restored.checkpoint['pending'],[1,0])
    def test_expected_known_endpoint_recovery_can_continue(self):
        m=PatternMap();a=m.add([self.a]*3);b=m.add([self.b]*3,a)
        m.edges.append([a,b,'right'])
        m.checkpoint={'origin':[a],'node':a,'offset':[0,0],'pending':None,'attempts':[],'blocked':[]}
        class Live:
            epoch='epoch'
            def admit(self):return True
            def action(self,a,d):
                return {'actual':'move_'+a+'_visual','stop':True,'tracking_coverage':1,'max_missing_pairs':0},None
        with tempfile.TemporaryDirectory() as folder,patch('identity_nav.publish_status'):
            path=Path(folder)/'atlas.npz';m.save(path,'epoch')
            with patch('identity_nav.sample',side_effect=[[self.a]*3,[self.a]*3,ValueError('lost'),[self.b]*3]):
                r=explore(Live(),30,1,path,resume=True)
            self.assertEqual(r['state'],'COMPLETE');self.assertEqual(r['verified_steps'],1)
            self.assertEqual(r['command_offset'],[1,0]);self.assertFalse(r['unverified_relocalization'])
if __name__=='__main__':unittest.main()
