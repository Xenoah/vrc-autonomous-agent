"""Bounded, software-side autonomy on *verified individual transitions*.
No public operation, unverified terrain, inferred reverse edges, or raw frame storage.
A human clears the initial teaching area once; the software selects and checks each edge.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse,ctypes,hashlib,json,time,uuid,math,os
import numpy as np
from agent_supervisor import Admission,Lease,STOP,RUNS,game_status,EXPECTED
from sparse_world_map import SparseMap
from visual_atlas import Landmark,quality
from connection_state import current,private_solo_now
from ui_role import ROLE, current as hud_role
from smoke_live_landmark import frame
from live_replay import window,append,listener_matches
from continuous_motion import pulse
AUTO_STOP=RUNS/'autonomy-stop.flag'
AUTO_STATUS=RUNS/'autonomy-status.json'

def publish_status(state,**extra):
    # Deliberately contains no game identifiers, imagery or spatial coordinates.
    data={'state':state,'updated':time.time(),**extra}
    tmp=AUTO_STATUS.with_name(AUTO_STATUS.name+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False),encoding='utf-8');os.replace(tmp,AUTO_STATUS)

ACTIONS=('forward','backward','left','right','look_left','look_right')
@dataclass(frozen=True)
class Edge:
    source:str;target:str;action:str;duration:float
    def valid(self):
        return self.source!=self.target and self.action in ACTIONS and .05<=self.duration<=(.1 if self.action.startswith('look_') else .2)

def choose_edge(edges,node,visits,blocked=()):
    """Prefer least traversed outgoing transitions, then least visited target. No invented reverse."""
    candidates=[e for e in edges if e.valid() and e.source==node and e not in blocked]
    return min(candidates,key=lambda e:(visits.get(('edge',e.source,e.target,e.action),0),visits.get(('node',e.target),0),e.action,e.target),default=None)

def exact_view(a,b):
    q=quality(a,b)
    if q and q['inliers']>=32 and q['ratio']>=.75 and q['coverage']>=4 and q['view_displacement']<=.015 and q['error_norm']<=.009:return q
    return None

def unique_hit(hits):
    # Large, independently matched support disambiguates adjacent views.
    if not hits:return None
    if len(hits)==1:return hits[0][3]
    by_count=sorted(hits,key=lambda x:(-x[1],x[0],x[2]))
    a,b=by_count[:2]
    if a[1]>=45 and a[1]>=1.35*b[1] and a[2]<=b[2]+.002:return a[3]
    by_displacement=sorted(hits,key=lambda x:(x[0],-x[1]))
    a,b=by_displacement[:2]
    if b[0]-a[0]>=.004 and a[1]>=.8*b[1]:return a[3]
    return None

def node_name(name):return name.split('@',1)[0]

def locate(map_,img):
    try:p,d=map_.features(img)
    except ValueError:return None
    query=Landmark('camera',p,d);hits={}
    for f in map_.frames:
        q=exact_view(query,Landmark(f.name,f.points,f.descriptors))
        if q:
            name=node_name(f.name);hit=(q['view_displacement'],q['inliers'],q['error_norm'],name)
            if name not in hits or hit[1]>hits[name][1]:hits[name]=hit
    return unique_hit(list(hits.values()))

def yaw_hint(map_,img,target=None):
    try:p,d=map_.features(img)
    except ValueError:return None
    query=Landmark('camera',p,d);hits=[]
    for f in map_.frames:
        if '@' in f.name:continue
        q=quality(query,Landmark(f.name,f.points,f.descriptors))
        if q and q['inliers']>=60 and q['ratio']>=.85 and q['coverage']>=4 and q['error_norm']<=.009:
            hits.append((q['inliers'],f.name,q))
    hits.sort(key=lambda t:-t[0])
    if not hits or (len(hits)>1 and hits[0][0]<1.35*hits[1][0]):return None
    _,name,q=hits[0];dx=q['delta_norm_x'];dy=q['delta_norm_y']
    if target is not None and target!=name:return None
    if not .015<abs(dx)<=.075 or abs(dy)>min(.012,abs(dx)*.30):return None
    return {'node':name,'direction':'left' if dx>0 else 'right','error':abs(dx)}

def recover_view(map_,live,img,target=None):
    # Turning only: no translation without an independently verified location.
    for _ in range(3):
        found=locate(map_,img)
        if found is not None:return found if target is None or found==target else None
        hint=yaw_hint(map_,img,target)
        if not hint or not live.admit():return None
        r,img=live.fine(hint['direction'])
        if not r.get('stop') or r.get('tracking_coverage',0)<.85 or r.get('max_missing_pairs',999)>3:return None
        if (hint['direction']=='left' and r.get('delta_x_px',0)<=.5) or (hint['direction']=='right' and r.get('delta_x_px',0)>=-.5):return None
        found=locate(map_,img)
        if found is not None:return found if found==hint['node'] else None
        next_hint=yaw_hint(map_,img,hint['node'])
        if not next_hint or next_hint['error']>=hint['error']-.003:return None
        target=hint['node']
    return None

def verified(result,action):
    try:return result.get('actual')==EXPECTED[action] and result.get('stop') is True and float(result.get('tracking_coverage',0))>=.85 and result.get('max_missing_pairs',999)<=3
    except (TypeError,ValueError):return False

def consensus(observe,expected=None,first=None):
    # Intermittent feature coverage can alternate with valid frames.
    # At least two exact matches; a conflicting match always vetoes movement.
    hits=[] if first is None else [first]
    for _ in range(4):
        value=observe()
        if value is None:continue
        if expected is not None and value!=expected:return None
        if hits and value!=hits[0]:return None
        hits.append(value)
        if len(hits)>=2:return value
    return None

def confirm_position(observe, expected):
    first=observe()
    if first==expected:return True
    if first is not None:return False
    return consensus(observe,expected)==expected

def policy_loop(edges,start,observe,act,admit,*,max_steps=12,seconds=45,clock=time.monotonic,on_progress=lambda *a:None):
    if not 1<=max_steps<=30 or not 1<=seconds<=120:raise ValueError('bounded autonomous session')
    visits={};rows=[];t0=clock();node=start
    def result(state,reason):return {'state':state,'reason':reason,'verified_steps':len(rows),'rows':rows,'raw_frames_saved':False,'metric':False}
    for _ in range(max_steps):
        if clock()-t0>=seconds:return result('COMPLETE','time budget')
        if not admit():return result('STOPPED','isolation, role or connection lost')
        try:position_ok=confirm_position(observe,node)
        except Exception:position_ok=False
        if not position_ok:return result('REVIEW','visual position not uniquely verified')
        edge=choose_edge(edges,node,visits)
        if edge is None:return result('COMPLETE','no verified outgoing transition')
        if not admit():return result('STOPPED','admission lost before input')
        try:score,target=act(edge)
        except Exception:return result('REVIEW','input or tracking interrupted; no retry')
        if not verified(score,edge.action) or target!=edge.target or not admit():
            out=result('REVIEW','motion or endpoint unverified; no retry');out['last_attempt']={'action':edge.action,'expected_target':edge.target,'observed_target':target,'actual':score.get('actual'),'stop':score.get('stop'),'coverage':score.get('tracking_coverage'),'max_gap':score.get('max_missing_pairs')};return out
        rows.append({'source':node,'target':target,'action':edge.action});visits[('edge',node,target,edge.action)]=visits.get(('edge',node,target,edge.action),0)+1;visits[('node',target)]=visits.get(('node',target),0)+1;node=target;on_progress(len(rows),edge.action)
    return result('COMPLETE','step budget')

class Live:
    def __init__(self,world,permit):
        if not permit.allowed() or (STOP.exists() or AUTO_STOP.exists()) or not private_solo_now():raise RuntimeError('fresh Invite-only solo handoff required')
        self.world=world;self.h,self.pid=window();self.epoch=current()['epoch'];self.start=time.monotonic();self.role=json.loads(ROLE.read_text(encoding='utf-8'))
        if not self.epoch or self.role.get('epoch')!=self.epoch or self.role.get('pid')!=self.pid or self.role.get('world')!=hashlib.sha256(world.encode()).hexdigest() or not 0<=time.time()-self.role.get('updated',0)<=600:raise RuntimeError('fresh world-specific HUD calibration required')
    def admit(self):
        try:return bool(not STOP.exists() and not AUTO_STOP.exists() and current()['epoch']==self.epoch and private_solo_now() and window()==(self.h,self.pid) and ctypes.windll.user32.GetForegroundWindow()==self.h and time.time()-self.role['updated']<=600)
        except Exception:return False
    def observe(self):
        if not self.admit() or not listener_matches(self.pid) or hud_role(self.world)!='gameplay':raise RuntimeError('gameplay not verified')
        return frame()
    def fine(self,direction):
        if not self.admit() or hud_role(self.world)!='gameplay':raise RuntimeError('fresh gameplay required')
        r,_,_=pulse(direction,kind='fine_look',duration=.025,admit=self.admit)
        return r,self.observe()
    def action(self,action,duration):
        if not self.admit() or hud_role(self.world)!='gameplay':raise RuntimeError('fresh gameplay required')
        r,_,perf=pulse(action[5:] if action.startswith('look_') else action,kind='look' if action.startswith('look_') else 'move',duration=duration,admit=self.admit)
        if not self.admit():raise RuntimeError('isolation lost')
        return r,self.observe()

def store(path,map_,edges,epoch):
    path.parent.mkdir(exist_ok=True);map_.save(path.with_suffix('.npz'))
    path.write_text(json.dumps({'epoch':epoch,'edges':[e.__dict__ for e in edges],'raw_frames_saved':False}),encoding='utf-8')

def enroll(map_,live,node,img,source=None):
    # Multiple stationary, independently acquired feature views. No raw frames saved.
    map_.add(node,img,from_name=source)
    for i in range(1,4):
        try:map_.add(f'{node}@{i}',live.observe())
        except ValueError:continue

def teach(live,route,duration,path):
    if not 1<=len(route)<=6 or any(r not in ACTIONS for r in route):raise ValueError('bounded teacher-cleared route')
    map_=SparseMap(live.world,max_frames=64);edges=[];before=live.observe();enroll(map_,live,'n0',before);node='n0'
    for a in route:
        step=.075 if a.startswith('look_') else duration
        r,img=live.action(a,step)
        if not verified(r,a):break
        target=locate(map_,img)
        if target==node:break
        if target is None:
            target='n'+str(len({node_name(f.name) for f in map_.frames}));enroll(map_,live,target,img,node)
        edges.append(Edge(node,target,a,step));node=target
    if edges:store(path,map_,edges,live.epoch)
    return {'verified_edges':len(edges),'nodes':len({node_name(f.name) for f in map_.frames}),'raw_frames_saved':False,'metric':False,'policy_saved':bool(edges)}

def run(live,path,steps,seconds):
    data=json.loads(path.read_text(encoding='utf-8'));m=SparseMap.load(path.with_suffix('.npz'),live.world)
    if data['epoch']!=live.epoch:raise RuntimeError('teaching graph belongs to another connection epoch')
    edges=[Edge(**e) for e in data['edges']];names={node_name(x.name) for x in m.frames}
    if not edges or any(not e.valid() or e.source not in names or e.target not in names for e in edges):raise RuntimeError('invalid verified graph')
    def obs():return locate(m,live.observe())
    def act(e):
        r,img=live.action(e.action,e.duration);target=locate(m,img)
        # Wait for fresh *passive* endpoint confirmation if the first visual observation is ambiguous; never repeat input.
        if target!=e.target and verified(r,e.action):
            if target is None:target=consensus(lambda:locate(m,live.observe()),e.target)
            # No corrective input after contradictory localization.
        return r,target
    start=obs()
    if start is None:start=consensus(obs)
    if start is None:start=recover_view(m,live,live.observe())
    if start is None:return {'state':'REVIEW','reason':'unknown starting view','verified_steps':0}
    return policy_loop(edges,start,obs,act,live.admit,max_steps=steps,seconds=seconds,on_progress=lambda n,a:publish_status('RUNNING',verified_steps=n,last_action=a))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('teach','run'));p.add_argument('--world',required=True);p.add_argument('--route',nargs='+',choices=ACTIONS);p.add_argument('--duration-ms',type=int,choices=(100,150,200),default=200);p.add_argument('--graph',choices=('graph','translation','multiview'),default='graph');p.add_argument('--steps',type=int,default=12);p.add_argument('--seconds',type=int,default=45)
    for k in ('muse-released','private-solo','owner-present','gameplay-visible','clear-floor','manual-stop-ready'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args();permit=Admission(a.muse_released,a.private_solo,a.owner_present,a.gameplay_visible,a.clear_floor,a.manual_stop_ready);path=RUNS/f'autonomous-verified-{a.graph}.json'
    with Lease():
        live=Live(a.world,permit)
        publish_status('TEACHING' if a.mode=='teach' else 'RUNNING',verified_steps=0)
        try:
            out=teach(live,a.route or [],a.duration_ms/1000,path) if a.mode=='teach' else run(live,path,a.steps,a.seconds)
        except BaseException:
            publish_status('STOPPED',reason='exception or interruption');raise
        publish_status(out.get('state','TEACH_COMPLETE' if out.get('policy_saved') else 'REVIEW'),verified_steps=out.get('verified_steps',0),reason=out.get('reason','teaching ended'))
    print(json.dumps(out,allow_nan=False))
    if a.mode=='teach' and not out.get('policy_saved'):raise SystemExit(2)