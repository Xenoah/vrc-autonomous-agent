import unittest
from autonomous_controller import Edge,choose_edge,policy_loop,verified,unique_hit,confirm_position
from connection_state import isolation
class AutoTest(unittest.TestCase):
    def setUp(self):
        self.edges=[Edge('a','b','forward',.2),Edge('a','c','right',.2),Edge('b','a','backward',.2),Edge('c','a','left',.2)]
    def test_chooses_unvisited(self):
        self.assertEqual(choose_edge(self.edges,'a',{}).target,'b');self.assertEqual(choose_edge(self.edges,'a',{('edge','a','b','forward'):1}).target,'c')
    def test_independent_autonomous_choice(self):
        node=['a'];calls=[]
        def act(e):
            calls.append(e.action);node[0]=e.target;return {'actual':'move_'+e.action+'_visual','stop':True,'tracking_coverage':1.,'max_missing_pairs':0},e.target
        r=policy_loop(self.edges,'a',lambda:node[0],act,lambda:True,max_steps=4)
        self.assertEqual(r['verified_steps'],4);self.assertEqual(calls,['forward','backward','right','left'])
    def test_temporal_confirmation(self):
        x=iter([None,'n0',None,'n0']);self.assertTrue(confirm_position(lambda:next(x),'n0'))
        x=iter([None,'n1','n0']);self.assertFalse(confirm_position(lambda:next(x),'n0'))
        x=iter(['n1','n0',None]);self.assertFalse(confirm_position(lambda:next(x),'n0'))
    def test_adjacent_views(self):
        self.assertEqual(unique_hit([(.0125,100,.0013,'n0'),(.01026,49,.00221,'n1')]),'n0')
        self.assertIsNone(unique_hit([(.0125,90,.0013,'n0'),(.01026,92,.00221,'n1')]))
    def test_loss_and_no_inferred_reverse(self):
        r=policy_loop(self.edges,'a',lambda:'lost',lambda e:self.fail('must not send'),lambda:True);self.assertEqual(r['state'],'REVIEW')
        self.assertIsNone(choose_edge(self.edges[:1],'b',{}));self.assertFalse(verified({'actual':'move_forward_visual','stop':True,'tracking_coverage':.4,'max_missing_pairs':0},'forward'))
        r=policy_loop(self.edges,'a',lambda:'a',lambda e:self.fail('must not send'),lambda:False);self.assertEqual(r['state'],'STOPPED')
    def test_isolation(self):
        base=b'[Behaviour] Entering Room\n[Behaviour] Joining wrld:123~private(x)\nWorld loaded\n[Behaviour] Entering world\n[Behaviour] OnPlayerJoined player\n'
        self.assertTrue(isolation(base));self.assertFalse(isolation(base.replace(b'~private(x)',b'')));self.assertFalse(isolation(base+b'[Behaviour] OnPlayerJoined other\n'));self.assertFalse(isolation(base+b'[Behaviour] OnLeftRoom\n'));self.assertFalse(isolation(base.split(b'World loaded')[1]))
if __name__=='__main__':unittest.main()