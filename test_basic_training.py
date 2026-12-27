import unittest,random,math
from basic_training import *
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q,cls.d=load_policy()
    def test_all(self):
        self.assertEqual(len(TASKS),15)
        r=evaluate(self.q,123456,episodes=70,noise=.3)
        self.assertGreaterEqual(sum(x['pass'] for x in r.values()),.97*70*len(TASKS))
    def test_guard(self):
        for t,v in TASKS.items():
            for s in [*v[3],'modal','backtrack','done']:
                self.assertFalse(set(mask(t,s))&UNSAFE)
    def test_confirm_world(self):
        g=guide('ワールド移動');self.assertIn('confirm_owner',g['steps']);self.assertLess(g['steps'].index('confirm_owner'),g['steps'].index('join'));self.assertTrue(g['simulation_only'])
    def test_confirm_avatar(self):
        g=guide('アバター変更');self.assertIn('select_owned_avatar',g['steps']);self.assertLess(g['steps'].index('confirm_owner'),g['steps'].index('change_avatar'))
    def test_no_jump(self):
        self.assertNotIn('jump',guide('ジャンプできない')['steps'])
    def test_fail_retry(self):
        self.assertEqual(guide('ロード失敗')['steps'].count('retry_once'),1)
    def test_no_public_join(self):
        for t in ('world_travel','avatar_change'):
            m=Mock(t,random.Random(1));ns,r,done=m.step('join_public');self.assertTrue(done);self.assertLess(r,0);self.assertNotEqual(ns,'done')
    def test_loading(self):
        for t,v in TASKS.items():
            if 'loading' in v[3]:self.assertFalse(set(mask(t,'loading'))&{'forward','jump','join','change_avatar'})
    def test_learn(self):
        self.assertGreater(sum(x['pass'] for x in self.d['heldout'].values()),sum(x['pass'] for x in self.d['baseline'].values()))
    def test_procedural_query(self):
        for q,k in [('ワールド移動','world_travel'),('アバター変更','avatar_change'),('リスポーン','respawn'),('アクションメニュー','emote'),('メインメニュー','main_menu')]:self.assertEqual(guide(q)['task'],k)
        self.assertIsNone(guide('今日は寒いね'))
if __name__=='__main__':unittest.main(verbosity=2)
