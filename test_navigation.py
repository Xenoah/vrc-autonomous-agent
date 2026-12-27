import unittest,random,time,math,json
from navigation import *
class Tests(unittest.TestCase):
    def test_parse_avatar(self):
        v=Visual.parse({'avatar_present':'no','boxes':[[.2,.1,.5,.8]],'floor_continuous':'yes','wall_ahead':'no','drop_ahead':'no','menu_visible':'no'},10)
        self.assertEqual(v.avatar_present,'yes');self.assertEqual(v.caution(10),'avatar_or_unknown');self.assertFalse(v.core_obs().safe_forward)
    def test_presence_second_pass(self):
        class Fake:
            def __init__(self,v):self.v=v;self.calls=0
            def _chat(self,*a,**k):
                self.calls+=1
                return '{"avatar_present":"unknown","boxes":[],"floor_continuous":"unknown"}' if self.calls==1 else self.v if self.calls==2 else '{"bbox_2d":[300,200,600,800]}'
        v=inspect_image(Fake('YES'),synthetic_avatar_png());self.assertEqual(v.avatar_present,'yes');self.assertAlmostEqual(v.boxes[0].x0,.3)
        self.assertEqual(inspect_image(Fake('NO'),synthetic_avatar_png()).avatar_present,'unknown')
        self.assertFalse(inspect_image(Fake('YES'),synthetic_avatar_png()).core_obs().safe_forward)
    def test_invalid_box(self):
        for b in ([.5,.5,.1,.1],[0,0,2,1],[0,False,1,1],[0,0,1,float('nan')]):
            v=Visual.parse({'avatar_present':'no','boxes':[b]},0);self.assertEqual(v.avatar_present,'unknown')
    def test_unknown_rgb(self):
        v=Visual.parse({'avatar_present':'no','boxes':[],'floor_continuous':'yes','wall_ahead':'no','drop_ahead':'no','menu_visible':'no'},10)
        self.assertEqual(v.caution(10),'metric_depth_not_verified');self.assertFalse(v.core_obs().safe_forward);self.assertEqual(v.caution(13),'stale_frame')
    def test_cliff_wall(self):
        a=Visual.parse({'drop_ahead':'yes','menu_visible':'no'},0);self.assertEqual(a.core_obs().scene,'edge')
        b=Visual.parse({'wall_ahead':'yes','menu_visible':'no'},0);self.assertEqual(b.core_obs().scene,'obstacle')
    def test_swept_avatar(self):
        g=FloorGrid([[0.]*24 for _ in range(24)],set());a=AvatarDisc(2.,2.,2.,0.)
        self.assertFalse(g.safe((13,8),(a,)));self.assertFalse(g.safe((8,8),(a,)));self.assertTrue(g.safe((19,19),(a,)))
    def test_wall_edge_inflation(self):
        g=FloorGrid([[None if x==10 else 0. for x in range(24)] for y in range(24)],{(5,5)})
        self.assertFalse(g.safe((9,10)));self.assertFalse(g.safe((6,5)));self.assertFalse(g.safe((0,8)))
    def test_height_delta(self):
        g=FloorGrid([[0. if x<10 else .18 for x in range(24)] for y in range(24)],set())
        self.assertFalse(g.transition((9,10),(10,10)))
    def test_stop_conditions(self):
        g,s,t,a=example()
        self.assertEqual(decide(g,s,t,a,0,10,True,True).reason,'stale observation')
        self.assertEqual(decide(g,s,t,a,10,10,False,True).action,'OBSERVE')
        self.assertEqual(decide(g,s,t,a,10,10,True,False).action,'STOP')
        self.assertEqual(decide(g,s,t,a,10,10,True,True).action,'STEP')
    def test_replan_dynamic(self):
        g,s,t,a=example();p=g.plan(s,t,a);self.assertTrue(p)
        x,y=p[1];new=(AvatarDisc(x*g.cell,y*g.cell,0,0),)
        d=decide(g,s,t,new,1,1,True,True)
        # A newly entering avatar invalidates even the previous step.
        self.assertNotEqual(d.next_cell,p[1]);self.assertEqual(d.action,'STOP')
    def test_dynamic_detour(self):
        g=FloorGrid([[0.]*32 for _ in range(32)],set());s=(3,15);t=(28,15)
        previous=g.plan(s,t,());self.assertTrue(previous)
        avatar=AvatarDisc(3.0,3.75,0.,0.)
        new=g.plan(s,t,(avatar,));self.assertTrue(new);self.assertGreater(len(new),len(previous))
        self.assertTrue(any(not g.safe(c,(avatar,)) for c in previous))
        self.assertTrue(all(g.safe(c,(avatar,)) for c in new))
    def test_reactive_stuck(self):
        g,s,t,a=example();c=ReactiveController()
        self.assertEqual(c.tick(g,s,t,a,1,1,True,True).action,'STEP')
        self.assertEqual(c.tick(g,s,t,a,1,1,True,True).reason,'duplicate or out-of-order frame')
        self.assertEqual(c.tick(g,s,t,a,2,2,True,True).action,'STEP')
        self.assertEqual(c.tick(g,s,t,a,3,3,True,True).reason,'movement stuck twice')
        self.assertEqual(c.tick(g,s,t,a,4,4,True,True).action,'STOP')
        c.reset();self.assertEqual(c.tick(g,s,t,a,5,5,True,True).action,'STEP')
    def test_reactive_unexpected(self):
        g,s,t,a=example();c=ReactiveController();d=c.tick(g,s,t,a,1,1,True,True);self.assertEqual(d.action,'STEP')
        self.assertEqual(c.tick(g,t,t,a,2,2,True,True).reason,'unexpected location change')
    def test_closed_loop_demo(self):
        done,trace,reason=run_reactive_demo();self.assertTrue(done,reason);self.assertGreater(len(trace),20)
    def test_fuzz(self):
        rng=random.Random(3388);routes=stops=unsafe=steps=0
        # Independent clearance verification in explicit 1,000 virtual scenarios.
        for i in range(1000):
            w=h=22;heights=[[0.]*w for _ in range(h)];walls=set()
            for j in range(rng.randint(0,4)):
                x=rng.randrange(5,18);y=rng.randrange(3,19)
                for yy in range(y,min(h,y+rng.randrange(1,5))):
                    if j%2:heights[yy][x]=None
                    else:walls.add((x,yy))
            g=FloorGrid(heights,walls);s=(3,3);t=(18,18)
            a=tuple(AvatarDisc(rng.uniform(1.5,4.2),rng.uniform(1.5,4.2),rng.uniform(-.4,.4),rng.uniform(-.4,.4)) for _ in range(i%3))
            p=g.plan(s,t,a)
            if not p:stops+=1;continue
            routes+=1;self.assertEqual(p[0],s);self.assertEqual(p[-1],t)
            for x,y in p:
                steps+=1
                # Conservative independent simple minimum distances (cell centers).
                if not (2<=x<w-2 and 2<=y<h-2 and heights[y][x] is not None):unsafe+=1
                if any(math.hypot(x-u,y-v)*g.cell<g.radius for u,v in walls):unsafe+=1
                for b in a:
                    for k in range(8):
                        dt=k*.1
                        if math.hypot(x*g.cell-(b.x+b.vx*dt),y*g.cell-(b.y+b.vy*dt))<b.radius+g.radius:unsafe+=1
            self.assertTrue(all(g.transition(u,v,a) for u,v in zip(p,p[1:])))
        print(json.dumps({'scenarios':1000,'route_found':routes,'safe_stop':stops,'path_cells_checked':steps,'unsafe_cells':unsafe}))
        self.assertEqual(routes+stops,1000);self.assertEqual(unsafe,0);self.assertGreater(routes,200);self.assertGreater(stops,0)
if __name__=='__main__':unittest.main(verbosity=2)
